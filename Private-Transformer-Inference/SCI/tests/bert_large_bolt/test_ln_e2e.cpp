// =====================================================================
// End-to-end LN_part2 round-trip validation:
//   shares -> mpc_to_ckks -> [optional CKKS chain] -> ckks_to_mpc -> shares
//
// Confirms that:
//   * `Bert_ckks::mpc_to_ckks`     (MPC  -> CKKS conversion)
//   * `Bert_ckks::ckks_to_mpc`     (CKKS -> MPC conversion)
// successfully round-trip additive shares of a value through the same
// CKKS pipeline used by LN_part2 in the production BERT inference flow.
//
// Unlike `test_conv_roundtrip` (which stays in the plaintext domain
// via ckks_ntt/ckks_intt only), this test goes through real
// encrypt -> rescale -> mod_switch -> decrypt operations against the
// production BMM2_LN coefficient-modulus chain, so it captures the
// CKKS-chain noise contribution to the round-trip error in addition
// to the conversion-protocol noise.
//
// Chain modes selectable via `chain` argument:
//   0  encrypt + decrypt only (parms_lvl=L, scale=2^s_he)
//   1  encrypt + rescale_to_next + mod_switch_to_lvl1 + decrypt
//      (parms_lvl=1, scale=2^(s_he - 60), e.g. 2^(44-60) negative).
//      This matches what Plan E's VERIFY-LN-SHARES diagnostic does
//      to ln_diag_cts before calling ckks_to_mpc, but only if scale
//      stays positive - we cap the descent to keep scale > 2^10.
//   2  encrypt + ct*pt(1.0) + rescale + mod_switch_to_lvl1 + decrypt
//      (one mult_plain, mimicking ct*pt(gamma) in LN_part2)
//   3  encrypt + ct*pt(1.0) + ct*ct(1.0) + 2x rescale +
//      mod_switch_to_lvl1 + decrypt
//      (full LN_part2 identity chain: gamma=1, sigma=1, beta=0)
//
// Since the secret key is shared between ALICE and BOB by the
// HE_CKKS constructor (semi-honest two-party setup), either party
// can decrypt -- this test has BOB encrypt and ALICE decrypt, then
// ALICE produces zeros for ckks_to_mpc and BOB produces the real
// decrypted plaintext (mirroring the BLB Plan E protocol).
// =====================================================================

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>
#include "ckks_bert.h"
#include "ckks_scale_config.h"
#include "utils/ArgMapping/ArgMapping.h"

using namespace sci;
using namespace std;
using namespace seal;

namespace {

uint64_t mask_bw(int ell) {
  return (ell >= 64) ? ~uint64_t{0} : ((uint64_t{1} << ell) - 1);
}

int64_t sign_extend(uint64_t v, int ell) {
  if (ell >= 64) return (int64_t)v;
  uint64_t bit = uint64_t{1} << (ell - 1);
  uint64_t m = mask_bw(ell);
  v &= m;
  if (v & bit) return (int64_t)(v | ~m);
  return (int64_t)v;
}

// Hand-written replicas of Bert_ckks::{mpc_to_ckks, ckks_to_mpc} so this
// test can stand alone (no BERT model load).  Logic mirrors the
// production paths in ckks_bert_basic.cpp -- including the new
// "two-precision" pre-IFFT lift in mpc_to_ckks and the wide-ring FFT
// + post-FFT scale shift in ckks_to_mpc.
vector<Plaintext>
local_mpc_to_ckks(vector<vector<HE_CKKS::scalar_t>> &x, int slot, uint64_t Q,
                  int bitwidth, int s_in, int s_out, HE_CKKS *he,
                  NonLinear &nl) {
  const int poly_degree = slot * 2;

  // "Two-precision" MPC pre-IFFT lift: if s_in < fft_scale, locally
  // left-shift the shares so the IFFT runs at fft_scale (matches the
  // fwd-FFT precision in ckks_to_mpc).
  int s_fft = he->fft_scale;
  int lift_bits = s_fft - s_in;
  if (lift_bits < 0) lift_bits = 0;
  if (lift_bits > 0) {
    uint64_t lmask = (bitwidth >= 64) ? ~uint64_t{0}
                                       : ((uint64_t{1} << bitwidth) - 1ULL);
    for (size_t i = 0; i < x.size(); i++) {
      for (size_t j = 0; j < x[i].size(); j++) {
        x[i][j] = (x[i][j] << lift_bits) & lmask;
      }
    }
    s_in = s_fft;
  }

  vector<vector<HE_CKKS::scalar_t>> x_ifft(x.size());
  for (size_t i = 0; i < x.size(); i++) {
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

  // BLB-CRT sign-correct lift -- see Bert_ckks::mpc_to_ckks for rationale.
  {
    const uint64_t Q_half = Q >> 1;
    for (size_t k = 0; k < flat_field.size(); k++) {
      uint64_t v = flat_field[k];
      if (v >= Q_half) {
        uint64_t mag = Q - v;
        flat_field[k] = (uint64_t)(-static_cast<int64_t>(mag));
      }
    }
  }

  vector<Plaintext> y(x.size());
  for (size_t i = 0; i < x.size(); i++) {
    vector<HE_CKKS::scalar_t> coeffs(poly_degree);
    for (int j = 0; j < poly_degree; j++) {
      coeffs[j] = flat_field[i * poly_degree + j];
    }
    he->ckks_ntt(coeffs, poly_degree, std::pow(2.0, s_out), y[i]);
  }
  return y;
}

vector<vector<HE_CKKS::scalar_t>>
local_ckks_to_mpc(vector<Plaintext> pts, int degree, uint64_t Q, int bit_out,
                  int s_out, HE_CKKS *he, NonLinear &nl) {
  const int slot_per_pt = degree / 2;
  vector<vector<std::complex<HE_CKKS::scalar_t>>> x_intt(pts.size());
  for (size_t i = 0; i < pts.size(); i++) x_intt[i] = he->ckks_intt(pts[i]);

  // "Two-precision" flow:
  //   Stage 1: field_to_ring(b_out=l_FFT, s_in=s_in_pt, s_out=s_fft).
  //   Stage 2: ckks_decode_int (integer FFT at l_FFT-bit, fft_scale).
  //   Stage 3: reduce(l_FFT -> bit_out), then right_shift(s_fft -> s_out).
  int s_in_pt = (std::abs(pts[0].scale()) < 1)
                    ? 0
                    : (int)std::round(std::log2(pts[0].scale()));
  int s_fft = he->fft_scale;
  if (s_fft < s_out) s_fft = s_out;
  int l_FFT = std::min(bit_out + 40, 64);
  if (l_FFT < bit_out) l_FFT = bit_out;

  size_t n_total = (size_t)pts.size() * (size_t)(degree);
  vector<HE_CKKS::scalar_t> flat_field(n_total);
  for (size_t i = 0; i < pts.size(); i++) {
    for (int j = 0; j < degree; j++) {
      flat_field[i * (size_t)degree + j] = (HE_CKKS::scalar_t)x_intt[i][j].real();
    }
  }
  vector<HE_CKKS::scalar_t> flat_wide(n_total);
  nl.field_to_ring(MAX_THREADS, flat_field.data(), Q, flat_wide.data(),
                   (int)n_total, l_FFT, s_in_pt, s_fft);

  // Integer FFT at l_FFT-bit ring, fft_scale precision.
  vector<vector<HE_CKKS::scalar_t>> x_back(pts.size());
  for (size_t i = 0; i < pts.size(); i++) {
    vector<HE_CKKS::complex_t> in(degree);
    for (int j = 0; j < degree; j++) {
      in[j] = HE_CKKS::complex_t(flat_wide[i * (size_t)degree + j], 0);
    }
    x_back[i] = he->ckks_decode_int(in, degree, l_FFT, /*half=*/false);
  }

  int total_slots = (int)pts.size() * slot_per_pt;
  vector<HE_CKKS::scalar_t> y_flat(total_slots);
  for (size_t i = 0; i < x_back.size(); i++) {
    memcpy(y_flat.data() + i * (size_t)slot_per_pt, x_back[i].data(),
           (size_t)slot_per_pt * sizeof(uint64_t));
  }
  if (l_FFT > bit_out) {
    vector<HE_CKKS::scalar_t> y_reduced(total_slots);
    nl.reduce(MAX_THREADS, y_flat.data(), y_reduced.data(), total_slots,
              l_FFT, bit_out, s_fft);
    y_flat.swap(y_reduced);
  }
  if (s_fft > s_out) {
    vector<HE_CKKS::scalar_t> y_shifted(total_slots);
    nl.right_shift(MAX_THREADS, y_flat.data(), s_fft - s_out,
                   y_shifted.data(), total_slots, bit_out, s_fft, false);
    y_flat.swap(y_shifted);
  }
  uint64_t mask_out = (bit_out >= 64) ? ~uint64_t{0}
                                       : ((uint64_t{1} << bit_out) - 1ULL);
  for (auto &v : y_flat) v &= mask_out;
  for (size_t i = 0; i < x_back.size(); i++) {
    memcpy(x_back[i].data(),
           y_flat.data() + i * (size_t)slot_per_pt,
           (size_t)slot_per_pt * sizeof(uint64_t));
  }
  return x_back;
}

void send_ct(NetIO *io, const Ciphertext &ct) {
  stringstream os;
  ct.save(os);
  string s = os.str();
  uint64_t n = s.size();
  io->send_data(&n, sizeof(uint64_t));
  io->send_data(s.c_str(), n);
}
void recv_ct(NetIO *io, SEALContext *ctx, Ciphertext &ct) {
  uint64_t n;
  io->recv_data(&n, sizeof(uint64_t));
  vector<char> buf(n);
  io->recv_data(buf.data(), n);
  stringstream is;
  is.write(buf.data(), n);
  ct.load(*ctx, is);
}

void send_pt(NetIO *io, const Plaintext &pt) {
  stringstream os;
  pt.save(os);
  string s = os.str();
  uint64_t n = s.size();
  io->send_data(&n, sizeof(uint64_t));
  io->send_data(s.c_str(), n);
}
void recv_pt(NetIO *io, SEALContext *ctx, Plaintext &pt) {
  uint64_t n;
  io->recv_data(&n, sizeof(uint64_t));
  vector<char> buf(n);
  io->recv_data(buf.data(), n);
  stringstream is;
  is.write(buf.data(), n);
  pt.load(*ctx, is);
}

}  // namespace

int main(int argc, char **argv) {
  int party = 0;
  int port = 8000;
  string address = "127.0.0.1";

  // BMM2_LN production block defaults.
  int poly_degree = 32768;
  int s_mpc = 20;
  int s_he = 44;
  int fft_scale_arg = 25;
  int bitwidth = 40;
  int chain_mode = 3;        // 0=encdec, 1=rescale, 2=mp1, 3=mp1+ctct
  int n_polys = 1;
  uint64_t seed = 0xCAFEBABE;
  int verbose = 0;

  ArgMapping amap;
  amap.arg("r", party, "Role: 1=ALICE, 2=BOB");
  amap.arg("p", port, "Port number");
  amap.arg("ip", address, "Server IP (only used by BOB)");
  amap.arg("N", poly_degree, "poly_modulus_degree (default 32768)");
  amap.arg("s_mpc", s_mpc, "MPC fixed-point scale (default 20)");
  amap.arg("s_he", s_he, "HE plaintext scale (default 44)");
  amap.arg("fft_scale", fft_scale_arg, "FFT twiddle scale (default 25)");
  amap.arg("ell", bitwidth, "MPC bit-width (default 40)");
  amap.arg("chain", chain_mode,
           "Chain mode: 0=encdec, 1=rescale_only, 2=mp1, 3=mp1+ctct");
  amap.arg("npoly", n_polys, "number of polynomials (default 1)");
  amap.arg("seed", seed, "RNG seed");
  amap.arg("verbose", verbose, "verbose output");
  amap.parse(argc, argv);

  if (party != sci::ALICE && party != sci::BOB) {
    cerr << "party must be 1 (ALICE) or 2 (BOB)" << endl;
    return 1;
  }

  const int slot = poly_degree / 2;
  cout << "[LN_E2E] party=" << party << " N=" << poly_degree
       << " s_mpc=" << s_mpc << " s_he=" << s_he
       << " fft_scale=" << fft_scale_arg
       << " ell=" << bitwidth << " chain_mode=" << chain_mode
       << " npoly=" << n_polys << endl;

  // Use BMM2_LN production CRT layout exactly so get_Q() matches Plan E.
  vector<int> coeff_bits = {60, 34, 60, 60, 60, 60, 60};
  sci::NetIO *io = new sci::NetIO(party == sci::ALICE ? nullptr : address.c_str(), port);
  HE_CKKS *he = new HE_CKKS(party, io, poly_degree, coeff_bits,
                             fft_scale_arg, s_he);
  NonLinear nl(party, address, port + 100);

  uint64_t Q = he->get_Q();
  cout << "[LN_E2E] Q=" << Q << "  (lo64 of first_parms_id coeff modulus)" << endl;

  // Generate reference x at scale 2^s_mpc and additive shares.
  std::mt19937_64 ref_rng(seed);
  std::uniform_real_distribution<double> ref_dist(-1.0, 1.0);
  std::mt19937_64 share_rng(seed ^ 0xA5A5A5A5);
  const uint64_t mask = mask_bw(bitwidth);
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
      x_share[p][i] = (party == sci::ALICE) ? r
                                            : ((x_int[p][i] - r) & mask);
    }
  }

  // ---------------------------------------------------------------
  // STEP 1: mpc_to_ckks  (each party encodes its own share locally)
  // ---------------------------------------------------------------
  cout << "[LN_E2E] STEP 1 mpc_to_ckks..." << endl;
  vector<Plaintext> pts =
      local_mpc_to_ckks(x_share, slot, Q, bitwidth, s_mpc, s_he, he, nl);
  cout << "[LN_E2E] mpc_to_ckks: pts.size=" << pts.size()
       << " pts[0].scale=2^" << log2(pts[0].scale()) << endl;

  // ---------------------------------------------------------------
  // STEP 2: BOB encrypts pts; ALICE has secret key and will compute
  //         ct = ct_BOB + pts_ALICE  (this is the joint ciphertext).
  //         Then ALICE applies the chosen chain.
  // ---------------------------------------------------------------
  vector<Ciphertext> ct(n_polys);
  if (party == sci::BOB) {
    for (int p = 0; p < n_polys; p++) {
      he->encryptor->encrypt(pts[p], ct[p]);
      send_ct(io, ct[p]);
    }
  } else {  // ALICE
    for (int p = 0; p < n_polys; p++) {
      recv_ct(io, he->context, ct[p]);
      he->evaluator->add_plain_inplace(ct[p], pts[p]);
    }
  }

  // ---------------------------------------------------------------
  // STEP 3: ALICE applies the LN-style CKKS chain.
  // ---------------------------------------------------------------
  if (party == sci::ALICE) {
    auto descend_to_lvl1 = [&](Ciphertext &c) {
      auto cd = he->context->get_context_data(c.parms_id());
      while (cd->next_context_data()) {
        he->evaluator->mod_switch_to_next_inplace(c);
        cd = he->context->get_context_data(c.parms_id());
      }
    };
    if (chain_mode == 0) {
      // No chain.  Decrypt at parms_lvl=L, scale=2^s_he.
    } else if (chain_mode == 1) {
      // rescale_to_next + mod_switch to lvl1.
      for (auto &c : ct) {
        he->evaluator->rescale_to_next_inplace(c);
        descend_to_lvl1(c);
      }
    } else if (chain_mode == 2) {
      // ct *= pt(1.0) ; rescale ; mod_switch_to_lvl1.
      Plaintext pt_one;
      vector<double> ones(slot, 1.0);
      he->encoder->encode(ones, std::pow(2.0, s_he), pt_one);
      for (auto &c : ct) {
        Plaintext pt = pt_one;
        he->evaluator->mod_switch_to_inplace(pt, c.parms_id());
        he->evaluator->multiply_plain_inplace(c, pt);
        he->evaluator->rescale_to_next_inplace(c);
        descend_to_lvl1(c);
      }
    } else {
      // ct *= pt(1.0) ; rescale ; ct *= ct(1.0) ; rescale ; mod_switch.
      // To get ct(1.0) we encrypt encoder->encode(1.0).
      Plaintext pt_one;
      vector<double> ones(slot, 1.0);
      he->encoder->encode(ones, std::pow(2.0, s_he), pt_one);
      Ciphertext ct_one;
      he->encryptor->encrypt(pt_one, ct_one);
      for (auto &c : ct) {
        // ct = ct * pt(1.0) ; rescale.
        Plaintext pt = pt_one;
        he->evaluator->mod_switch_to_inplace(pt, c.parms_id());
        he->evaluator->multiply_plain_inplace(c, pt);
        he->evaluator->rescale_to_next_inplace(c);
        // ct = ct * ct(1.0) ; relinearize ; rescale.
        Ciphertext c_one = ct_one;
        he->evaluator->mod_switch_to_inplace(c_one, c.parms_id());
        he->evaluator->multiply_inplace(c, c_one);
        he->evaluator->relinearize_inplace(c, *he->relin_keys);
        he->evaluator->rescale_to_next_inplace(c);
        descend_to_lvl1(c);
      }
    }
    cout << "[LN_E2E] post-chain ct[0]: parms_lvl="
         << he->context->get_context_data(ct[0].parms_id())->chain_index() + 1
         << " scale=2^" << log2(ct[0].scale()) << endl;
    // Send post-chain cts to BOB so BOB can decrypt.
    for (auto &c : ct) send_ct(io, c);
  } else {
    // BOB: receive post-chain cts from ALICE.
    for (auto &c : ct) recv_ct(io, he->context, c);
  }

  // ---------------------------------------------------------------
  // STEP 4: BOB decrypts; ALICE prepares a "zero" plaintext at the
  //         matching parms/scale.  Then both call ckks_to_mpc.
  // ---------------------------------------------------------------
  vector<Plaintext> pts_back(n_polys);
  if (party == sci::BOB) {
    for (int p = 0; p < n_polys; p++) {
      he->decryptor->decrypt(ct[p], pts_back[p]);
    }
  } else {
    for (int p = 0; p < n_polys; p++) {
      vector<double> zero_vec(slot, 0.0);
      he->encoder->encode(zero_vec, ct[p].parms_id(), ct[p].scale(),
                          pts_back[p]);
    }
  }
  cout << "[LN_E2E] pts_back[0]: parms_lvl="
       << he->context->get_context_data(pts_back[0].parms_id())->chain_index() + 1
       << " scale=2^" << log2(pts_back[0].scale()) << endl;

  cout << "[LN_E2E] STEP 4 ckks_to_mpc..." << endl;
  uint64_t Q_back = he->get_Q(pts_back[0]);
  cout << "[LN_E2E] Q_back (post-chain)=" << Q_back << endl;
  vector<vector<HE_CKKS::scalar_t>> shares_back =
      local_ckks_to_mpc(pts_back, poly_degree, Q_back, bitwidth, s_mpc, he, nl);

  // ---------------------------------------------------------------
  // STEP 5: reveal -> compare to x_real.
  // ---------------------------------------------------------------
  vector<vector<HE_CKKS::scalar_t>> peer(n_polys, vector<HE_CKKS::scalar_t>(slot));
  if (party == sci::ALICE) {
    for (int p = 0; p < n_polys; p++)
      io->send_data(shares_back[p].data(), slot * sizeof(uint64_t));
    for (int p = 0; p < n_polys; p++)
      io->recv_data(peer[p].data(), slot * sizeof(uint64_t));
  } else {
    for (int p = 0; p < n_polys; p++)
      io->recv_data(peer[p].data(), slot * sizeof(uint64_t));
    for (int p = 0; p < n_polys; p++)
      io->send_data(shares_back[p].data(), slot * sizeof(uint64_t));
  }

  double mse = 0.0, abs_max_err = 0.0, abs_max_input = 0.0;
  vector<double> all_err;
  all_err.reserve((size_t)n_polys * (size_t)slot);
  int worst_idx = -1;
  int n_print = std::min(8, slot);
  for (int p = 0; p < n_polys; p++) {
    if (verbose > 0 || p == 0) {
      cout << "[LN_E2E] poly " << p << " first " << n_print << " elements:" << endl;
    }
    for (int i = 0; i < slot; i++) {
      uint64_t sum = (shares_back[p][i] + peer[p][i]) & mask;
      int64_t signed_sum = sign_extend(sum, bitwidth);
      double recovered = (double)signed_sum / scale_d;
      double err = recovered - x_real[p][i];
      double a_err = std::abs(err);
      mse += err * err;
      if (a_err > abs_max_err) {
        abs_max_err = a_err;
        worst_idx = p * slot + i;
      }
      all_err.push_back(a_err);
      abs_max_input = std::max(abs_max_input, std::abs(x_real[p][i]));
      if ((verbose > 0 || p == 0) && i < n_print) {
        cout << "    [" << i << "] x=" << x_real[p][i]
             << " x'=" << recovered
             << " err=" << err << endl;
      }
    }
  }
  size_t total = (size_t)n_polys * slot;
  mse /= total;
  std::sort(all_err.begin(), all_err.end());
  auto pct = [&](double p) {
    if (all_err.empty()) return 0.0;
    size_t k = std::min<size_t>(all_err.size() - 1,
                                (size_t)std::llround(p * (double)(all_err.size() - 1)));
    return all_err[k];
  };
  cout << "[LN_E2E] DONE chain_mode=" << chain_mode
       << " n=" << total
       << " abs_max_input=" << abs_max_input
       << " abs_max_err=" << abs_max_err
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
