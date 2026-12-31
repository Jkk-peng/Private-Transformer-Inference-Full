// Minimal isolation test for the BLB ring_to_field offset's effect on
// ciphertext-ciphertext multiplication (Option IV from the LN-part2 debug
// thread).  No LN context, no real model weights -- just:
//
//   (a) shared input x = constant (e.g. 1.0 broadcast over slots) at scale
//       2^s_out.
//   (b) mpc_to_ckks -> ALICE has pts_a, BOB has pts_b
//   (c) BOB encrypts pts_b -> ct_b, sends to ALICE
//   (d) ALICE: ct = ct_b + pts_a            <-- "add_plain" combine
//   (e) ALICE: ct1 = ct * encoded_ones      <-- "mult_plain(1.0)" check
//   (f) ALICE: ct2 = ct * ct                <-- "ct*ct" check
//   (g) ALICE decrypts each ciphertext with the shared SK and prints slot
//       values, comparing to the expected x and x*x.
//
// Goal: prove that ct*ct fundamentally breaks the slot-domain round-trip
// when ALICE applies the wrap-around offset to her ring_to_field shares.
// Toggle the offset via BLB_DISABLE_RING2FIELD_OFFSET=1.

#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <thread>
#include <vector>
#include "linear_ckks.h"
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

int64_t sign_extend(uint64_t v, int ell) {
  if (ell >= 64) return (int64_t)v;
  uint64_t bit = uint64_t{1} << (ell - 1);
  uint64_t m = mask_bw(ell);
  v &= m;
  if (v & bit) return (int64_t)(v | ~m);
  return (int64_t)v;
}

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

  // BLB-CRT sign-correct: ring_to_field returns shares in [0, Q) where Q
  // is the LO64 of the multi-prime CRT product, NOT a true single prime.
  // ckks_ntt then CRT-decomposes each uint64 across every prime p_j via
  // ``barrett_reduce_64(v, p_j)``. For j=0 (p_0 == Q) both the unsigned
  // value v and the signed value (v - Q) yield the same digit, but for
  // j>=1 they DIFFER mod p_j. Without this lift, ckks_ntt picks the
  // unsigned interpretation (giving a HUGE positive across primes >0)
  // and SEAL's decode reconstructs ~+14897 per slot in our test instead
  // of the intended -0.0625. With the lift, we manually convert v >= Q/2
  // to (int64_t)(v - Q) (a small negative), and ckks_ntt's ``is_negative``
  // branch CRT-decomposes the signed value consistently across all primes.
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

void print_slots(const string &tag, const vector<double> &slots, int n_show = 8) {
  double max_abs = 0, mean = 0;
  for (double v : slots) {
    max_abs = std::max(max_abs, std::abs(v));
    mean += v;
  }
  mean /= (double)slots.size();
  cout << tag << " abs-max=" << max_abs << " mean=" << mean
       << " slots[0.." << n_show << "]:";
  for (int i = 0; i < n_show; i++) cout << " " << slots[i];
  cout << endl;
}

void decrypt_and_show(const string &tag, Ciphertext &ct, HE_CKKS *he,
                      double expected_slot_val) {
  Plaintext pt;
  he->decryptor->decrypt(ct, pt);
  vector<double> dec_slots(he->num_slots);
  he->encoder->decode(pt, dec_slots);
  cout << "[" << tag << "] parms_lvl="
       << he->context->get_context_data(ct.parms_id())->chain_index()
       << " scale=2^" << std::round(std::log2(ct.scale())) << endl;
  print_slots("    " + tag, dec_slots);
  double err_max = 0;
  for (double v : dec_slots) err_max = std::max(err_max, std::abs(v - expected_slot_val));
  cout << "    " << tag << " expected_slot=" << expected_slot_val
       << " err_max_vs_expected=" << err_max << endl;
}

}  // namespace

int main(int argc, char **argv) {
  int party = 0;
  int port = 8000;
  string address = "127.0.0.1";
  // Match the BLB BMM2_LN block parameters (where the LN_part2 chain runs):
  // poly_mod=32768, coeff_modulus={60, 34, 60, 60, 60, 60, 60}.  Matters
  // because get_Q() returns lo64 of the multi-prime CRT product, and
  // ckks_ntt then re-interprets that value as int64; if Q > 2^63 the
  // wrap-around flips sign and corrupts the offset path entirely
  // (this is a separate, multi-prime/single-prime mismatch bug, NOT the
  // offset bug we are isolating here).  Using the exact LN_part2 chain
  // gives Q ~= 2.62e+17 (~2^57.86 < 2^63), the regime under which the
  // offset-induced slot bias is the small -0.0625 we observed in PlanB.
  int poly_degree = 32768;
  int s_in = 20;
  int s_out = 44;
  int bitwidth = 40;
  double x_real_val = 1.0;
  uint64_t seed = 0xDECAFFEE;

  ArgMapping amap;
  amap.arg("r", party, "Role: 1=ALICE, 2=BOB");
  amap.arg("p", port, "Port number");
  amap.arg("ip", address, "Server IP (only used by BOB)");
  amap.arg("N", poly_degree, "poly_modulus_degree (default 16384)");
  amap.arg("s_in", s_in, "input MPC scale (default 20)");
  amap.arg("s_out", s_out, "output CKKS plaintext scale (default 44)");
  amap.arg("ell", bitwidth, "MPC bit-width (default 40)");
  amap.arg("xval", x_real_val, "real-valued slot input (default 1.0)");
  amap.parse(argc, argv);

  if (party != sci::ALICE && party != sci::BOB) {
    cerr << "party must be 1 (ALICE) or 2 (BOB)" << endl;
    return 1;
  }
  const int slot = poly_degree / 2;

  cout << "[CTCT] party=" << party << " N=" << poly_degree
       << " s_in=" << s_in << " s_out=" << s_out
       << " ell=" << bitwidth << " xval=" << x_real_val << endl;

  // Match LN_part2's BMM2_LN block exactly: 5 ciphertext primes of 60
  // bits + 1 internal 34-bit prime + 1 special prime of 60 bits.  This
  // reproduces the same multi-prime CRT layout used in production, so
  // get_Q() returns the same lo64 (~2.62e+17) and ckks_ntt does not
  // overflow the int64 reinterpretation path.
  vector<int> coeff_bits = {60, 34, 60, 60, 60, 60, 60};
  int fft_scale = s_in;
  int he_scale = s_out;
  sci::NetIO *io = new sci::NetIO(party == sci::ALICE ? nullptr : address.c_str(), port);
  HE_CKKS *he = new HE_CKKS(party, io, poly_degree, coeff_bits, fft_scale, he_scale);
  NonLinear nl(party, address, port + 100);

  // -----------------------------------------------------------------
  // Build deterministic shares: BOB holds the entire value, ALICE has 0.
  // (This is exactly the LN_part2 sigma-broadcast situation, which is
  // where the offset bug manifests most cleanly.)
  // -----------------------------------------------------------------
  const uint64_t mask = mask_bw(bitwidth);
  const double scale_in_d = std::pow(2.0, s_in);
  uint64_t int_x = ((uint64_t)std::llround(x_real_val * scale_in_d)) & mask;

  vector<vector<HE_CKKS::scalar_t>> x_share(1, vector<HE_CKKS::scalar_t>(slot));
  if (party == sci::ALICE) {
    for (int i = 0; i < slot; i++) x_share[0][i] = 0;
  } else {  // BOB
    for (int i = 0; i < slot; i++) x_share[0][i] = int_x;
  }

  uint64_t Q = he->get_Q();
  cout << "[CTCT] using Q=" << Q << " (single-prime first_parms)" << endl;

  // -----------------------------------------------------------------
  // Step 1: mpc_to_ckks
  // -----------------------------------------------------------------
  cout << "[CTCT] running mpc_to_ckks..." << endl;
  vector<Plaintext> pts =
      local_mpc_to_ckks(x_share, slot, Q, bitwidth, s_in, s_out, he, nl);

  // -----------------------------------------------------------------
  // Step 1.5: each party LOCALLY decodes its own pts to see what slot
  // value it is contributing.  Useful to see the offset's footprint.
  // -----------------------------------------------------------------
  {
    vector<double> dec_slots(slot);
    he->encoder->decode(pts[0], dec_slots);
    string tag = (party == sci::ALICE) ? "[CTCT] ALICE local pts" : "[CTCT] BOB local pts";
    print_slots(tag, dec_slots);
  }

  // -----------------------------------------------------------------
  // Step 2: BOB encrypts pts_b -> ct_b, sends to ALICE.
  //         ALICE: ct = ct_b + pts_a.
  //         Both parties end up holding the same Ciphertext `ct`
  //         (BOB additionally holds the original pts_b for sanity).
  // -----------------------------------------------------------------
  Ciphertext ct;
  if (party == sci::BOB) {
    he->encryptor->encrypt(pts[0], ct);
    stringstream os;
    ct.save(os);
    string ct_ser = os.str();
    uint64_t ct_size = ct_ser.size();
    io->send_data(&ct_size, sizeof(uint64_t));
    io->send_data(ct_ser.c_str(), ct_size);
  } else {  // ALICE
    uint64_t ct_size;
    io->recv_data(&ct_size, sizeof(uint64_t));
    char *buf = new char[ct_size];
    io->recv_data(buf, ct_size);
    stringstream is;
    is.write(buf, ct_size);
    ct.load(*he->context, is);
    delete[] buf;
    he->evaluator->add_plain_inplace(ct, pts[0]);
  }
  // Make BOB also have the combined ciphertext (so both can decrypt and
  // print).  Simplest: ALICE serialises the post-add ciphertext and sends
  // back to BOB.
  if (party == sci::ALICE) {
    stringstream os;
    ct.save(os);
    string ct_ser = os.str();
    uint64_t ct_size = ct_ser.size();
    io->send_data(&ct_size, sizeof(uint64_t));
    io->send_data(ct_ser.c_str(), ct_size);
  } else {
    uint64_t ct_size;
    io->recv_data(&ct_size, sizeof(uint64_t));
    char *buf = new char[ct_size];
    io->recv_data(buf, ct_size);
    stringstream is;
    is.write(buf, ct_size);
    ct.load(*he->context, is);
    delete[] buf;
  }

  // -----------------------------------------------------------------
  // STAGE A: decrypt ct (post-add_plain).  Expected slot = x_real_val.
  // -----------------------------------------------------------------
  if (party == sci::ALICE) {
    decrypt_and_show("STAGE_A_post_add_plain", ct, he, x_real_val);
  }

  // -----------------------------------------------------------------
  // STAGE B: ct1 = ct * encode(1.0)  (mult_plain).  Expected slot
  //          = x_real_val.
  // -----------------------------------------------------------------
  if (party == sci::ALICE) {
    Plaintext pt_one;
    vector<double> ones(slot, 1.0);
    he->encoder->encode(ones, std::pow(2.0, s_out), pt_one);
    he->evaluator->mod_switch_to_inplace(pt_one, ct.parms_id());
    Ciphertext ct1 = ct;
    he->evaluator->multiply_plain_inplace(ct1, pt_one);
    he->evaluator->rescale_to_next_inplace(ct1);
    decrypt_and_show("STAGE_B_post_mult_plain(1.0)", ct1, he, x_real_val);
  }

  // -----------------------------------------------------------------
  // STAGE C: ct2 = ct * ct  (CT*CT, the suspect step).  Expected slot
  //          = x_real_val^2.
  // -----------------------------------------------------------------
  if (party == sci::ALICE) {
    Ciphertext ct2 = ct;
    he->evaluator->square_inplace(ct2);
    he->evaluator->relinearize_inplace(ct2, *he->relin_keys);
    he->evaluator->rescale_to_next_inplace(ct2);
    decrypt_and_show("STAGE_C_post_ct*ct", ct2, he,
                     x_real_val * x_real_val);
  }

  delete he;
  delete io;
  return 0;
}
