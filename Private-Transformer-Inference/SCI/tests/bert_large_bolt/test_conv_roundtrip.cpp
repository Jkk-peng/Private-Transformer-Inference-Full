// Standalone correctness test for the BLB MPC<->CKKS conversion pipeline
// described in Section 6 / Appendix C of "Breaking the Layer Barrier".
//
// Goal:  given a fixed-point reference vector x in R^{N/2}, additively shared
// over Z_2^l between ALICE and BOB, run the LOCAL pipeline:
//
//      [[x]]_2^l  --(mpc_to_ckks)-->  pts in A_{N,Q}
//      pts        --(ckks_to_mpc)-->  [[x']]_2^l
//
// then reveal both parties' x' shares, sum them and compare against x.
//
// We deliberately do NOT exercise the interactive HE encrypt/decrypt sub-
// protocol here: each party feeds its own Plaintext share back into
// ckks_to_mpc (i.e. simulates "P0 has [[tmp]]_q^0, P1 has [[tmp]]_q^1" right
// after CKKS decryption + masking, before NTT->INTT in algorithm 1).  The
// only network traffic comes from the ring_to_field / field_to_ring MPC
// primitives that are part of the local mpc_to_ckks / ckks_to_mpc and the
// final reveal.
//
// The test bypasses Bert_ckks weight loading entirely so it can run in any
// directory without preexisting BERT weights.

#include <fstream>
#include <iostream>
#include <thread>
#include <cmath>
#include <random>
#include <vector>
#include "linear_ckks.h"   // pulls HE_CKKS / Linear_ckks via include chain
#include "nonlinear.h"
#include "ckks_scale_config.h"
#include "utils/ArgMapping/ArgMapping.h"

using namespace sci;
using namespace std;
using namespace seal;

namespace {

uint64_t mask_bw(int ell) {
  return (ell >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ell) - 1);
}

// Two's-complement sign extension: take the low `ell` bits of v and treat
// them as a signed `ell`-bit integer, return the corresponding int64_t.
int64_t sign_extend(uint64_t v, int ell) {
  if (ell >= 64) return (int64_t)v;
  uint64_t bit = uint64_t{1} << (ell - 1);
  uint64_t m = mask_bw(ell);
  v &= m;
  if (v & bit) {
    // negative: sign-extend
    return (int64_t)(v | ~m);
  }
  return (int64_t)v;
}

// Replication of Bert_ckks::mpc_to_ckks.  Each party calls this on its OWN
// share; the function exchanges with the peer only inside the call to
// nonlinear.ring_to_field.
vector<Plaintext> local_mpc_to_ckks(vector<vector<HE_CKKS::scalar_t>> &x,
                                    int slot,
                                    uint64_t Q,
                                    int bitwidth,
                                    int s_in,
                                    int s_out,
                                    HE_CKKS *he,
                                    NonLinear &nl) {
  const int poly_degree = slot * 2;
  vector<vector<HE_CKKS::scalar_t>> x_ifft(x.size());
  const int thread_num = (int)x.size() > 64 ? 64 : (int)x.size();
#pragma omp parallel for num_threads(thread_num)
  for (int i = 0; i < (int)x.size(); i++) {
    x_ifft[i] = he->ckks_encode(x[i], slot, /*half=*/false);
  }

  vector<HE_CKKS::scalar_t> flat_ring(x_ifft.size() * x_ifft[0].size());
  vector<HE_CKKS::scalar_t> flat_field(flat_ring.size());
  for (size_t i = 0; i < x_ifft.size(); i++) {
    for (size_t j = 0; j < x_ifft[i].size(); j++) {
      flat_ring[i * x_ifft[i].size() + j] = x_ifft[i][j];
    }
  }

  nl.ring_to_field(MAX_THREADS, flat_ring.data(), Q, flat_field.data(),
                   (int)flat_ring.size(), bitwidth, s_in, s_out);

  vector<Plaintext> y(x.size());
#pragma omp parallel for num_threads(thread_num)
  for (int i = 0; i < (int)x.size(); i++) {
    vector<HE_CKKS::scalar_t> coeffs(poly_degree);
    for (int j = 0; j < poly_degree; j++) {
      coeffs[j] = flat_field[i * poly_degree + j];
    }
    he->ckks_ntt(coeffs, poly_degree, std::pow(2.0, s_out), y[i]);
  }
  return y;
}

// Replication of Bert_ckks::ckks_to_mpc.
vector<vector<HE_CKKS::scalar_t>> local_ckks_to_mpc(vector<Plaintext> &pts,
                                                    int degree,
                                                    uint64_t Q,
                                                    int bit_out,
                                                    int s_out,
                                                    HE_CKKS *he,
                                                    NonLinear &nl) {
  const int slot = degree / 2;
  const int thread_num = (int)pts.size() > 64 ? 64 : (int)pts.size();
  vector<vector<std::complex<HE_CKKS::scalar_t>>> x_intt(pts.size());
#pragma omp parallel for num_threads(thread_num)
  for (int i = 0; i < (int)pts.size(); i++) {
    x_intt[i] = he->ckks_intt(pts[i]);
  }

  vector<HE_CKKS::scalar_t> flat_field(x_intt.size() * x_intt[0].size());
  vector<HE_CKKS::scalar_t> flat_ring(flat_field.size());
  for (size_t i = 0; i < x_intt.size(); i++) {
    for (size_t j = 0; j < x_intt[i].size(); j++) {
      flat_field[i * x_intt[i].size() + j] = x_intt[i][j].real();
    }
  }

  int s_in = (std::abs(pts[0].scale()) < 1) ? 0 : (int)std::round(std::log2(pts[0].scale()));
  nl.field_to_ring(MAX_THREADS, flat_field.data(), Q, flat_ring.data(),
                   (int)flat_field.size(), bit_out, s_in, s_out);

  // BLB §C.4: lift to wide ring (l_FFT = min(bit_out + 40, 64)) before the
  // local FFT decode so the per-stage probabilistic truncation has a +40
  // statistical-security buffer (capped at 64 because per-share storage is
  // uint64).  Then run the integer FFT (ckks_decode_int) which performs an
  // arithmetic right-shift by fft_scale after every twiddle multiply.
  // Finally mask back to bit_out -- this is the ``[m']_b^l = [m']_b^{l+40}
  // mod 2^l'' step in the paper.
  int l_FFT = std::min(bit_out + 40, 64);
  if (l_FFT < bit_out) l_FFT = bit_out;
  vector<HE_CKKS::scalar_t> flat_wide(flat_ring.size());
  nl.extend(MAX_THREADS, flat_ring.data(), flat_wide.data(),
            (int)flat_ring.size(), bit_out, l_FFT, s_out);

  vector<vector<HE_CKKS::scalar_t>> y(pts.size());
#pragma omp parallel for num_threads(thread_num)
  for (int i = 0; i < (int)pts.size(); i++) {
    vector<HE_CKKS::complex_t> in(degree);
    for (int j = 0; j < degree; j++) {
      in[j] = HE_CKKS::complex_t(flat_wide[i * degree + j], 0);
    }
    y[i] = he->ckks_decode_int(in, degree, l_FFT, /*half=*/false);
  }
  if (l_FFT > bit_out) {
    uint64_t mask_bit_out = (bit_out == 64) ? ~uint64_t{0}
                                            : ((1ULL << bit_out) - 1ULL);
    for (auto &row : y) {
      for (auto &v : row) v &= mask_bit_out;
    }
  }
  return y;
}

}  // namespace

int main(int argc, char **argv) {
  int party = 0;          // 1=ALICE, 2=BOB
  int port = 8000;
  string address = "127.0.0.1";
  int poly_degree = 16384;
  // The local IFFT (HE_CKKS::ckks_encode) folds the 1/N normalization into
  // ``fix = round(2^fft_scale / N)``.  When fft_scale < logN the rounded
  // scalar is 0 and the IFFT collapses to zero.  fft_scale also bounds the
  // signed-shift in mul_root, so we want fft_scale >= logN AND >= a few extra
  // bits of headroom. Default to 25 here for tighter CKKS<->MPC conversion
  // error. (Set s>=logN at minimum.)
  // BLB §C.4 -- the conversion can run with three independent fixed-point
  // scales:
  //   * s_mpc     = MPC fixed-point precision used for non-linear ops (the
  //                 ``user side'' scale).  Defaults to 13.
  //   * s_he      = HE plaintext scale (= log2(pts.scale())).  Defaults
  //                 to 25 -- larger than s_mpc, since the HE chain wants
  //                 more headroom for noise, while non-linear circuits
  //                 work at a tighter precision.
  //   * fft_scale = twiddle precision (in bits) used by the integer FFT
  //                 (`ckks_decode_int').  Set to 25 by default for a smaller
  //                 conversion error. This is *not* the data scale -- twiddles are
  //                 stored as `int64' fixed-point values with `fft_scale'
  //                 fractional bits, and every butterfly applies a local
  //                 probabilistic right-shift by `fft_scale' after the
  //                 twiddle multiply.
  // ``s'' (the legacy single-scale knob) is kept as a back-compat alias
  // that overrides all three when set explicitly.
  int s_mpc = 13;
  int s_he = 25;
  int fft_scale_arg = 25;
  int s_legacy = -1;
  int bitwidth = 37;
  int n_polys = 1;        // number of polynomials worth of slots to test
  uint64_t seed = 0xC0FFEE;
  int verbose = 0;

  ArgMapping amap;
  amap.arg("r", party, "Role: 1=ALICE, 2=BOB");
  amap.arg("p", port, "Port number");
  amap.arg("ip", address, "Server IP (only used by BOB)");
  amap.arg("N", poly_degree, "poly_modulus_degree (default 16384)");
  amap.arg("s", s_legacy, "Legacy single-scale alias for s_mpc=s_he=fft_scale=s");
  amap.arg("s_mpc", s_mpc, "MPC fixed-point scale (default 13)");
  amap.arg("s_he", s_he, "HE plaintext scale (default 25)");
  amap.arg("fft_scale", fft_scale_arg, "FFT twiddle scale (default 25)");
  amap.arg("ell", bitwidth, "MPC bit-width (default 37)");
  amap.arg("npoly", n_polys, "number of polynomials to test");
  amap.arg("seed", seed, "RNG seed (default 0xC0FFEE)");
  amap.arg("verbose", verbose, "verbose output level");
  amap.parse(argc, argv);

  if (s_legacy >= 0) {
    s_mpc = s_he = fft_scale_arg = s_legacy;
  }
  // Back-compat alias used by stage diagnostics that still call the old
  // single-scale `ckks_decode' (double FFT).  All such stages assume s_in
  // == s_out == s_mpc, so we point `s' at s_mpc.
  const int s = s_mpc;

  if (party != sci::ALICE && party != sci::BOB) {
    cerr << "party must be 1 (ALICE) or 2 (BOB)" << endl;
    return 1;
  }
  const int slot = poly_degree / 2;

  cout << "[ROUNDTRIP] party=" << party
       << " N=" << poly_degree
       << " slot=" << slot
       << " s_mpc=" << s_mpc
       << " s_he=" << s_he
       << " fft_scale=" << fft_scale_arg
       << " ell=" << bitwidth
       << " n_polys=" << n_polys
       << endl;

  // -----------------------------------------------------------------
  // Wire-up: HE_CKKS + NonLinear directly (no Bert_ckks, no model).
  // -----------------------------------------------------------------
  // Use BLB block-1 attention defaults so the round-trip exercises the
  // same parameters as the real pipeline.
  // BLB block-1 layout has 5 primes ({60,60,60,60,60}); the conversion
  // sees just first_parms (the ciphertext modulus, special prime
  // excluded), which here is 60 bits and fits in uint64.  We pick a
  // tighter chain {60, 30} so the test exercises Q close to 2^60 with
  // the smallest valid SEAL CKKS chain (one ciphertext prime + one
  // special).
  vector<int> coeff_bits = {60, 30};
  // ``fft_scale'' is the twiddle precision of the integer FFT path and
  // the right-shift amount applied after every butterfly.  ``he_scale''
  // is just stored on the HE_CKKS object as a hint.
  int fft_scale = fft_scale_arg;
  int he_scale = s_he;
  sci::NetIO *io = new sci::NetIO(party == sci::ALICE ? nullptr : address.c_str(), port);
  HE_CKKS *he = new HE_CKKS(party, io, poly_degree, coeff_bits, fft_scale, he_scale);
  // NonLinear creates its own IO/OT pack internally.
  NonLinear nl(party, address, port + 100);

  // -----------------------------------------------------------------
  // Generate reference x and additive shares.  Both parties seed the
  // PRG with the same value so they agree on `x_real`; ALICE picks the
  // random share share_A and BOB derives share_B = x - share_A mod 2^l.
  // -----------------------------------------------------------------
  std::mt19937_64 ref_rng(seed);
  std::uniform_real_distribution<double> ref_dist(-1.0, 1.0);
  std::mt19937_64 share_rng(seed ^ 0xA5A5A5A5);
  const uint64_t mask = mask_bw(bitwidth);
  // x_real lives in [-1, 1].  x_int = round(x_real * 2^s_mpc) is the
  // signed integer reference at MPC scale.  All shares we generate /
  // reveal are at this scale.
  const double scale_d = std::pow(2.0, s_mpc);

  vector<vector<double>> x_real(n_polys, vector<double>(slot));
  vector<vector<HE_CKKS::scalar_t>> x_int(n_polys, vector<HE_CKKS::scalar_t>(slot));
  vector<vector<HE_CKKS::scalar_t>> x_share(n_polys, vector<HE_CKKS::scalar_t>(slot));

  for (int p = 0; p < n_polys; p++) {
    for (int i = 0; i < slot; i++) {
      x_real[p][i] = ref_dist(ref_rng);
      int64_t iv = (int64_t)std::llround(x_real[p][i] * scale_d);
      x_int[p][i] = ((uint64_t)iv) & mask;
    }
  }
  for (int p = 0; p < n_polys; p++) {
    for (int i = 0; i < slot; i++) {
      uint64_t r = share_rng() & mask;
      if (party == sci::ALICE) {
        x_share[p][i] = r;
      } else {
        x_share[p][i] = (x_int[p][i] - r) & mask;
      }
    }
  }

  // -----------------------------------------------------------------
  // STAGE 0 sanity: "reveal" the input shares to make sure the additive
  // sharing (x_share_A + x_share_B mod 2^ell == x_int) is set up correctly.
  // -----------------------------------------------------------------
  {
    vector<uint64_t> peer0(slot);
    if (party == sci::ALICE) {
      io->send_data(x_share[0].data(), slot * sizeof(uint64_t));
      io->recv_data(peer0.data(), slot * sizeof(uint64_t));
    } else {
      io->recv_data(peer0.data(), slot * sizeof(uint64_t));
      io->send_data(x_share[0].data(), slot * sizeof(uint64_t));
    }
    int bad = 0;
    for (int i = 0; i < slot; i++) {
      uint64_t s_check = (x_share[0][i] + peer0[i]) & mask;
      if (s_check != (x_int[0][i] & mask)) bad++;
    }
    cout << "[STAGE0] additive-share self-check: " << bad << " / " << slot
         << " mismatches" << endl;
  }

  // -----------------------------------------------------------------
  // Round-trip
  // -----------------------------------------------------------------
  uint64_t Q = he->get_Q();
  cout << "[ROUNDTRIP] using Q=" << Q << " (=context.first_parms.total_coeff_modulus[0])" << endl;
  // Sanity-check: print every prime in the chain so the operator can confirm
  // Q (= product of the visible primes at first_parms_id) actually fits in 64
  // bits as required by the current (uint64) ring/field protocols.
  {
    auto &cm = he->context->get_context_data(he->context->first_parms_id())
                   ->parms()
                   .coeff_modulus();
    cout << "[ROUNDTRIP] first_parms coeff_modulus primes:";
    __uint128_t prod = 1;
    for (auto &m : cm) {
      cout << " " << m.value();
      prod *= (__uint128_t)m.value();
    }
    cout << "  product_lo=" << (uint64_t)prod
         << " product_hi=" << (uint64_t)(prod >> 64) << endl;
  }

  // -----------------------------------------------------------------
  // STAGE -1 sanity: pure local IFFT -> FFT round trip on x_int[0] alone
  // (no sharing, no NTT).  Verifies that the FFT/IFFT pair is itself the
  // exact inverse before we layer any other protocol on top.
  // -----------------------------------------------------------------
  if (party == sci::ALICE) {
    vector<HE_CKKS::scalar_t> ifft_out = he->ckks_encode(x_int[0], slot, false);
    vector<HE_CKKS::complex_t> fft_in(slot * 2);
    for (int j = 0; j < slot * 2; j++)
      fft_in[j] = HE_CKKS::complex_t(ifft_out[j], 0);
    vector<HE_CKKS::scalar_t> fft_out = he->ckks_decode(fft_in, slot * 2, false);
    cout << "[STAGE-1 local IFFT/FFT identity, no sharing] first 8 slots:" << endl;
    for (int i = 0; i < 8; i++) {
      int64_t in_v = sign_extend(x_int[0][i], bitwidth);
      int64_t out_v = sign_extend(fft_out[i], bitwidth);
      cout << "    [" << i << "] in=" << in_v << " out=" << out_v
           << " out/in=" << (in_v ? (double)out_v / (double)in_v : 0.0) << endl;
    }
  }

  // -----------------------------------------------------------------
  // STAGE -0.5: SHARED IFFT/FFT round trip (no NTT/INTT, no field<->ring).
  // Each party locally IFFTs its slot share -> coef share, then directly
  // FFTs back -> slot share, sums modulo 2^ell with peer.  This isolates
  // whether the local IFFT/FFT pair is linear over Z_{2^ell} when applied
  // to large random shares.
  // -----------------------------------------------------------------
  {
    vector<HE_CKKS::scalar_t> coeff_share = he->ckks_encode(x_share[0], slot, false);
    vector<HE_CKKS::complex_t> in(slot * 2);
    for (int j = 0; j < slot * 2; j++)
      in[j] = HE_CKKS::complex_t(coeff_share[j], 0);
    vector<HE_CKKS::scalar_t> slot_back = he->ckks_decode(in, slot * 2, false);
    vector<uint64_t> p_first(8), peer_first(8);
    for (int i = 0; i < 8; i++) p_first[i] = slot_back[i] & mask;
    if (party == sci::ALICE) {
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
    } else {
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
    }
    cout << "[STAGE-0.5 shared IFFT/FFT round-trip, no NTT] first 8 slots:" << endl;
    for (int i = 0; i < 8; i++) {
      uint64_t comb = (p_first[i] + peer_first[i]) & mask;
      int64_t obs = sign_extend(comb, bitwidth);
      int64_t exp_v = sign_extend(x_int[0][i], bitwidth);
      cout << "    [" << i << "] obs=" << obs << " expected=" << exp_v
           << " err=" << (obs - exp_v)
           << " (raw_self=0x" << std::hex << slot_back[i]
           << " peer=0x" << peer_first[i] << std::dec << ")"
           << endl;
    }
  }

  cout << "[ROUNDTRIP] running mpc_to_ckks..." << endl;
  // ``Two-precision'' MPC pre-FFT lift (mirror image of Stage 3 in
  // ckks_to_mpc).  The IFFT is computed at scale s_fft = fft_scale so
  // its truncation noise is at the wider precision; if we instead do
  // IFFT at scale s_mpc and then mul-by-2^(s_fft-s_mpc) in the field
  // domain, the IFFT integer rounding becomes 2^(s_fft-s_mpc) larger
  // when measured at scale s_fft, which the forward FFT amplifies by
  // sqrt(N).  Lifting in the MPC ring first keeps both directions at
  // the FFT precision.
  vector<vector<HE_CKKS::scalar_t>> x_share_lifted(x_share.size(),
      vector<HE_CKKS::scalar_t>(slot));
  int lift_bits = fft_scale - s_mpc;
  if (lift_bits < 0) lift_bits = 0;  // s_fft >= s_mpc by construction
  uint64_t lift_mask = (bitwidth == 64) ? ~uint64_t{0}
                                        : ((uint64_t{1} << bitwidth) - 1ULL);
  for (size_t p = 0; p < x_share.size(); p++) {
    for (int i = 0; i < slot; i++) {
      x_share_lifted[p][i] = (x_share[p][i] << lift_bits) & lift_mask;
    }
  }
  cout << "[STAGE-0.6 MPC pre-IFFT lift] s_mpc=" << s_mpc
       << " -> s_fft=" << fft_scale << " (left-shift by "
       << lift_bits << " bits in 2^" << bitwidth << " ring)" << endl;
  // Hand-rolled mpc_to_ckks so we can introspect intermediate stages.
  vector<vector<HE_CKKS::scalar_t>> x_ifft(x_share_lifted.size());
  for (size_t i = 0; i < x_share_lifted.size(); i++) {
    x_ifft[i] = he->ckks_encode(x_share_lifted[i], slot, false);
  }
  // STAGE 1: post-IFFT ring shares.  Reveal a sampling of poly coefficients
  // (raw uint64, BEFORE masking) so we can see whether IFFT preserves the
  // additive structure mod 2^bitwidth.
  {
    int N = slot * 2;
    vector<uint64_t> p_raw(16), peer_raw(16);
    int idxs[16];
    for (int k = 0; k < 8; k++) idxs[k] = k;             // first 8 coefficients
    for (int k = 0; k < 8; k++) idxs[8 + k] = N / 2 + k; // sample from middle
    for (int k = 0; k < 16; k++) p_raw[k] = x_ifft[0][idxs[k]];
    if (party == sci::ALICE) {
      io->send_data(p_raw.data(), 16 * sizeof(uint64_t));
      io->recv_data(peer_raw.data(), 16 * sizeof(uint64_t));
    } else {
      io->recv_data(peer_raw.data(), 16 * sizeof(uint64_t));
      io->send_data(p_raw.data(), 16 * sizeof(uint64_t));
    }
    // Compute abs-max of self / peer / combined-mod-2^ell.
    uint64_t abs_max_self = 0, abs_max_peer = 0;
    int64_t abs_max_comb = 0;
    for (int i = 0; i < N; i++) {
      uint64_t v = x_ifft[0][i];
      int64_t sv = (int64_t)v;
      uint64_t av = (uint64_t)std::llabs(sv);
      if (av > abs_max_self) abs_max_self = av;
    }
    cout << "[STAGE1 post-IFFT] N=" << N
         << " self abs-max(int64)=" << abs_max_self << endl;
    for (int k = 0; k < 16; k++) {
      uint64_t self64 = p_raw[k];
      uint64_t peer64 = peer_raw[k];
      uint64_t sum_lo = self64 + peer64;          // mod 2^64
      uint64_t sum_lo_mask = sum_lo & mask;
      int64_t sgn_mask = sign_extend(sum_lo_mask, bitwidth);
      int64_t sgn_full = (int64_t)sum_lo;         // signed mod 2^64
      cout << "    idx=" << idxs[k]
           << " self_int64=" << (int64_t)self64
           << " peer_int64=" << (int64_t)peer64
           << " sum64_int=" << sgn_full
           << " sum_mod_2^ell_signed=" << sgn_mask
           << endl;
    }
  }

  vector<HE_CKKS::scalar_t> flat_ring(x_ifft.size() * x_ifft[0].size());
  for (size_t i = 0; i < x_ifft.size(); i++)
    for (size_t j = 0; j < x_ifft[i].size(); j++)
      flat_ring[i * x_ifft[i].size() + j] = x_ifft[i][j];
  vector<HE_CKKS::scalar_t> flat_field(flat_ring.size());
  // ring_to_field: shift scale s_fft -> s_he (NOT s_mpc -> s_he).  We
  // already lifted the MPC shares from s_mpc to s_fft pre-IFFT (see
  // STAGE-0.6).  The IFFT output ``x_ifft'' is therefore labelled at
  // scale s_fft, not s_mpc.
  nl.ring_to_field(MAX_THREADS, flat_ring.data(), Q, flat_field.data(),
                   (int)flat_ring.size(), bitwidth, fft_scale, s_he);

  // STAGE 2: post-ring_to_field shares mod Q.
  {
    vector<uint64_t> p_first(8), peer_first(8);
    for (int i = 0; i < 8; i++) p_first[i] = flat_field[i] % Q;
    if (party == sci::ALICE) {
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
    } else {
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
    }
    cout << "[STAGE2 post-ring2field] coeff [0..8) self/peer/combined-mod-Q-signed:" << endl;
    for (int i = 0; i < 8; i++) {
      __uint128_t s128 = (__uint128_t)p_first[i] + (__uint128_t)peer_first[i];
      uint64_t comb = (uint64_t)(s128 % Q);
      int64_t sgn = (comb > Q / 2) ? (int64_t)comb - (int64_t)Q : (int64_t)comb;
      cout << "    [" << i << "] self=0x" << std::hex << p_first[i]
           << " peer=0x" << peer_first[i]
           << " sum_mod_Q=" << std::dec << comb
           << " signed=" << sgn << endl;
    }
  }

  vector<Plaintext> pts(x_ifft.size());
  for (size_t i = 0; i < x_ifft.size(); i++) {
    vector<HE_CKKS::scalar_t> coeffs(slot * 2);
    for (int j = 0; j < slot * 2; j++) coeffs[j] = flat_field[i * slot * 2 + j];
    // The CKKS plaintext is recorded at scale 2^s_he so that downstream
    // ckks_to_mpc can recover s_in_pt = s_he via round(log2(pts.scale())).
    he->ckks_ntt(coeffs, slot * 2, std::pow(2.0, s_he), pts[i]);
  }
  cout << "[ROUNDTRIP] mpc_to_ckks done; pts.size()=" << pts.size()
       << " pts[0].coeff_count=" << pts[0].coeff_count()
       << " pts[0].scale=" << pts[0].scale() << endl;

  cout << "[ROUNDTRIP] running ckks_to_mpc..." << endl;
  // Hand-rolled ckks_to_mpc with stage-by-stage diagnostics.
  vector<vector<std::complex<HE_CKKS::scalar_t>>> x_intt(pts.size());
  for (size_t i = 0; i < pts.size(); i++) x_intt[i] = he->ckks_intt(pts[i]);

  // STAGE 2.5 sanity: single-party identity check.
  // ckks_ntt -> ckks_intt should reproduce the input poly coeff exactly
  // (modulo Q, with the signed [-Q/2, Q/2] mapping at the end).  Any drift
  // here means the NTT layer itself is broken, independently of sharing.
  {
    int N_p = slot * 2;
    cout << "[STAGE2.5 ntt-intt identity] (party=" << party << ") first 8 coeffs:" << endl;
    for (int i = 0; i < 8; i++) {
      uint64_t in_val = flat_field[i] % Q;          // pre-NTT share in [0,Q)
      int64_t in_signed = (in_val > Q / 2) ? (int64_t)in_val - (int64_t)Q : (int64_t)in_val;
      int64_t out_signed = (int64_t)x_intt[0][i].real();
      // Bring out_signed into (-Q/2, Q/2]
      __int128 m = (__int128)out_signed % (__int128)Q;
      if (m > (__int128)(Q / 2)) m -= (__int128)Q;
      if (m < -((__int128)(Q / 2))) m += (__int128)Q;
      cout << "    [" << i << "] in_signed=" << in_signed
           << " intt_out_signed=" << out_signed
           << " intt_out_mod_Q=" << (int64_t)m
           << " delta=" << (int64_t)(m - in_signed) << endl;
    }
  }
  // STAGE 3: post-INTT shares.  We expect the per-coefficient SUM to equal
  // the post-ring2field sum modulo Q (intt is linear mod q).
  {
    vector<uint64_t> p_first(8), peer_first(8);
    for (int i = 0; i < 8; i++) p_first[i] = x_intt[0][i].real();
    if (party == sci::ALICE) {
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
    } else {
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
    }
    cout << "[STAGE3 post-INTT] coeff [0..8) self/peer/combined-mod-Q-signed:" << endl;
    for (int i = 0; i < 8; i++) {
      // ckks_intt may have emitted a SIGNED int64 (negative for x > Q/2).
      // Treat the uint64 as int64, sum, then compare mod Q.
      int64_t a = (int64_t)p_first[i];
      int64_t b = (int64_t)peer_first[i];
      __int128 s128 = (__int128)a + (__int128)b;
      // reduce signed sum into [-Q/2, Q/2]
      int64_t sgn = (int64_t)(s128 % (__int128)Q);
      if (sgn > (int64_t)Q / 2) sgn -= (int64_t)Q;
      if (sgn < -((int64_t)Q / 2)) sgn += (int64_t)Q;
      cout << "    [" << i << "] self_int64=" << a
           << " peer_int64=" << b
           << " sum_mod_Q_signed=" << sgn << endl;
    }
  }

  vector<HE_CKKS::scalar_t> flat_field2(x_intt.size() * x_intt[0].size());
  for (size_t i = 0; i < x_intt.size(); i++)
    for (size_t j = 0; j < x_intt[i].size(); j++)
      flat_field2[i * x_intt[i].size() + j] = x_intt[i][j].real();
  int s_in_back = (std::abs(pts[0].scale()) < 1) ? 0 : (int)std::round(std::log2(pts[0].scale()));
  // ``Two-precision'' field_to_ring (BLB §C.4 image, new flow):
  //   Stage 1.  Π_Ext^{q,2^⌈log₂q⌉} + scale shift s_he -> s_fft IN the
  //             ⌈log₂q⌉-bit ring + SiRNN signed-extend to ell = l_FFT.
  // Stages 2-3 (FFT decode + post-FFT scale shift to s_mpc) are below.
  int l_FFT = std::min(bitwidth + 40, 64);
  if (l_FFT < bitwidth) l_FFT = bitwidth;
  vector<HE_CKKS::scalar_t> flat_wide(flat_field2.size());
  nl.field_to_ring(MAX_THREADS, flat_field2.data(), Q, flat_wide.data(),
                   (int)flat_field2.size(),
                   /*b_out=*/l_FFT,
                   /*s_in =*/s_in_back,
                   /*s_out=*/fft_scale);
  // Diagnostics-only ``flat_ring2'' projection: low-bitwidth view of the
  // wide-ring share, useful for STAGE 4 sanity printing.  This is *not*
  // used downstream -- the FFT runs on flat_wide directly.
  vector<HE_CKKS::scalar_t> flat_ring2(flat_field2.size());
  uint64_t mask_ell = (bitwidth == 64) ? ~uint64_t{0}
                                       : ((uint64_t{1} << bitwidth) - 1ULL);
  for (size_t i = 0; i < flat_wide.size(); i++) flat_ring2[i] = flat_wide[i] & mask_ell;

  // STAGE 4: post-field_to_ring (back in Z_2^ell, signed).
  {
    vector<uint64_t> p_first(8), peer_first(8);
    for (int i = 0; i < 8; i++) p_first[i] = flat_ring2[i] & mask;
    if (party == sci::ALICE) {
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
    } else {
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
    }
    cout << "[STAGE4 post-field2ring(l_FFT,s_fft)] coeff [0..8) "
            "low-bitwidth view (sum at scale s_fft=" << fft_scale << "):"
         << endl;
    for (int i = 0; i < 8; i++) {
      uint64_t comb = (p_first[i] + peer_first[i]) & mask;
      int64_t sgn = sign_extend(comb, bitwidth);
      cout << "    [" << i << "] self=0x" << std::hex << p_first[i]
           << " peer=0x" << peer_first[i] << std::dec
           << " sum_signed_at_s_fft=" << sgn << endl;
    }
  }

  // STAGE 2 (FFT) -- integer FFT decode on the wide-ring shares
  // (l_FFT-bit, scale = fft_scale).  flat_wide already lives in
  // Z_{2^l_FFT} at scale 2^fft_scale because field_to_ring above was
  // called with b_out=l_FFT, s_out=fft_scale.
  vector<vector<HE_CKKS::scalar_t>> x_back(pts.size());
  for (size_t i = 0; i < pts.size(); i++) {
    vector<HE_CKKS::complex_t> in(slot * 2);
    for (int j = 0; j < slot * 2; j++) in[j] = HE_CKKS::complex_t(flat_wide[i * slot * 2 + j], 0);
    x_back[i] = he->ckks_decode_int(in, slot * 2, l_FFT, false);
  }

  // STAGE 3 -- ell drop and post-FFT scale shift s_fft -> s_mpc.
  // Reduce to the final bitwidth before right_shift so truncation's
  // 2^(ell-shift) wrap correction is computed in the ring that survives.
  // The scale truncation still operates on PER-SLOT values, so its 1/2-LSB
  // bias is not multiplied by N like the old per-coef pre-FFT truncation was.
  int slot_per_pt = (int)x_back[0].size();
  int total_slots = (int)x_back.size() * slot_per_pt;
  vector<HE_CKKS::scalar_t> y_flat(total_slots);
  for (int i = 0; i < (int)x_back.size(); i++) {
    memcpy(y_flat.data() + (size_t)i * slot_per_pt,
           x_back[i].data(),
           (size_t)slot_per_pt * sizeof(uint64_t));
  }

  // STAGE 4.5: PRE-right_shift COMBINED diagnostic at scale s_fft.
  // Reveals slot[0..7] mod 2^bitwidth of the FFT output BEFORE the
  // post-FFT scale shift and ell reduction.  Helps tell apart noise
  // introduced by the FFT itself vs the post-FFT MPC right_shift.
  {
    vector<uint64_t> p_first(8), peer_first(8);
    uint64_t mask_low = (bitwidth == 64) ? ~uint64_t{0} : ((uint64_t{1} << bitwidth) - 1ULL);
    for (int i = 0; i < 8; i++) p_first[i] = y_flat[i] & mask_low;
    if (party == sci::ALICE) {
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
    } else {
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
    }
    cout << "[STAGE4.5 pre-right_shift slots(@s_fft, low " << bitwidth << "b view)]:"
         << endl;
    for (int i = 0; i < 8; i++) {
      uint64_t comb = (p_first[i] + peer_first[i]) & mask_low;
      int64_t sgn_obs = sign_extend(comb, bitwidth);
      // Expected at scale s_fft: x_int slot-13-value * 2^(s_fft - s_mpc).
      int64_t exp_at_smpc = sign_extend(x_int[0][i], bitwidth);
      int64_t exp_at_sfft = (int64_t)((__int128)exp_at_smpc << (fft_scale - s_mpc));
      cout << "    [" << i << "] obs@s_fft=" << sgn_obs
           << " exp@s_fft=" << exp_at_sfft
           << " err=" << (sgn_obs - exp_at_sfft) << endl;
    }
  }

  if (l_FFT > bitwidth) {
    vector<HE_CKKS::scalar_t> y_reduced(total_slots);
    nl.reduce(MAX_THREADS, y_flat.data(), y_reduced.data(),
              total_slots, l_FFT, bitwidth, fft_scale);
    y_flat.swap(y_reduced);
  }
  if (fft_scale > s_mpc) {
    vector<HE_CKKS::scalar_t> y_shifted(total_slots);
    nl.right_shift(MAX_THREADS, y_flat.data(), fft_scale - s_mpc,
                   y_shifted.data(), total_slots, bitwidth, fft_scale,
                   /*msb=*/false);
    y_flat.swap(y_shifted);
  }
  for (auto &v : y_flat) v &= mask_ell;
  for (int i = 0; i < (int)x_back.size(); i++) {
    memcpy(x_back[i].data(),
           y_flat.data() + (size_t)i * slot_per_pt,
           (size_t)slot_per_pt * sizeof(uint64_t));
  }
  cout << "[ROUNDTRIP] ckks_to_mpc done; x_back.size()=" << x_back.size()
       << " x_back[0].size()=" << x_back[0].size()
       << " l_FFT=" << l_FFT << " fft_scale=" << fft_scale
       << " s_mpc=" << s_mpc << endl;

  // STAGE 5: post-FFT slot-share check, BEFORE the final reveal.  We compare
  // FFT(IFFT(share_self_slot_int)) reconstructed slot value against the
  // expected x_int slot value modulo 2^ell.  Big drifts here mean the local
  // FFT/IFFT is not Z_{2^ell}-linear (sum of party drifts blows up).
  {
    vector<uint64_t> p_first(8), peer_first(8);
    for (int i = 0; i < 8; i++) p_first[i] = x_back[0][i] & mask;
    if (party == sci::ALICE) {
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
    } else {
      io->recv_data(peer_first.data(), 8 * sizeof(uint64_t));
      io->send_data(p_first.data(), 8 * sizeof(uint64_t));
    }
    cout << "[STAGE5 post-FFT slots] first 8 slots:" << endl;
    for (int i = 0; i < 8; i++) {
      uint64_t comb = (p_first[i] + peer_first[i]) & mask;
      int64_t sgn_obs = sign_extend(comb, bitwidth);
      int64_t expected = sign_extend(x_int[0][i], bitwidth);
      cout << "    [" << i << "] obs_signed=" << sgn_obs
           << " expected_signed=" << expected
           << " err=" << (sgn_obs - expected) << endl;
    }
  }

  // -----------------------------------------------------------------
  // Reveal: each party sends its own x_back to the peer, then sum mod
  // 2^bitwidth and compare against x_real.
  // -----------------------------------------------------------------
  vector<vector<HE_CKKS::scalar_t>> peer(n_polys, vector<HE_CKKS::scalar_t>(slot));
  if (party == sci::ALICE) {
    for (int p = 0; p < n_polys; p++) io->send_data(x_back[p].data(), slot * sizeof(uint64_t));
    for (int p = 0; p < n_polys; p++) io->recv_data(peer[p].data(), slot * sizeof(uint64_t));
  } else {
    for (int p = 0; p < n_polys; p++) io->recv_data(peer[p].data(), slot * sizeof(uint64_t));
    for (int p = 0; p < n_polys; p++) io->send_data(x_back[p].data(), slot * sizeof(uint64_t));
  }

  double mse = 0.0, abs_max = 0.0, abs_max_input = 0.0;
  // Track per-slot |err|s so we can print a quick percentile summary
  // (worst few slots vs. typical RMSE).  This is the simplest way to
  // distinguish a SLOT-0 (DC) coherent-bias outlier from a uniformly
  // distributed FFT/truncation noise floor.
  vector<double> all_abs_err;
  all_abs_err.reserve((size_t)n_polys * (size_t)slot);
  int worst_idx = -1;
  int n_print = std::min(8, slot);
  for (int p = 0; p < n_polys; p++) {
    if (verbose > 0 || p == 0) {
      cout << "[ROUNDTRIP] poly " << p << " first " << n_print << " elements:" << endl;
    }
    for (int i = 0; i < slot; i++) {
      uint64_t sum = (x_back[p][i] + peer[p][i]) & mask;
      int64_t signed_sum = sign_extend(sum, bitwidth);
      double recovered = (double)signed_sum / scale_d;
      double err = recovered - x_real[p][i];
      mse += err * err;
      double a_err = std::abs(err);
      if (a_err > abs_max) {
        abs_max = a_err;
        worst_idx = p * slot + i;
      }
      all_abs_err.push_back(a_err);
      abs_max_input = std::max(abs_max_input, std::abs(x_real[p][i]));
      if ((verbose > 0 || p == 0) && i < n_print) {
        cout << "    [" << i << "] x=" << x_real[p][i]
             << " x'=" << recovered
             << " err=" << err
             << "  (raw share_self=0x" << std::hex << x_back[p][i]
             << " peer=0x" << peer[p][i] << std::dec << ")" << endl;
      }
    }
  }
  size_t total = (size_t)n_polys * slot;
  mse /= total;
  // Sort |err|s and emit a percentile summary.  When the noise floor is
  // dominated by FFT amplification of MPC truncation jitter, |err|@p50
  // and |err|@p99 should be within ~2x of RMSE.  An |err|@max that is
  // 100x larger than RMSE typically means a coherent DC bias (slot 0
  // outlier), an FFT-clamping issue, or a one-off protocol failure.
  std::sort(all_abs_err.begin(), all_abs_err.end());
  auto pct = [&](double p) {
    if (all_abs_err.empty()) return 0.0;
    size_t k = std::min<size_t>(all_abs_err.size() - 1,
                                (size_t)std::llround(p * (double)(all_abs_err.size() - 1)));
    return all_abs_err[k];
  };
  cout << "[ROUNDTRIP] DONE n=" << total
       << " abs_max_input=" << abs_max_input
       << " abs_max_err=" << abs_max
       << " RMSE=" << std::sqrt(mse)
       << " |err|@p50=" << pct(0.50)
       << " |err|@p90=" << pct(0.90)
       << " |err|@p99=" << pct(0.99)
       << " |err|@p999=" << pct(0.999)
       << " worst_global_idx=" << worst_idx
       << " (slot=" << (worst_idx % slot) << ", poly=" << (worst_idx / slot) << ")"
       << endl;

  delete he;
  delete io;
  return 0;
}
