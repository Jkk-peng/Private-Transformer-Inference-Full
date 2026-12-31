#include "FloatingPoint/fp-math.h"
#include "utils/ArgMapping/ArgMapping.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace sci;
using namespace std;

namespace {

uint64_t mask_bw(int ell) {
  return ell >= 64 ? ~uint64_t{0} : ((uint64_t{1} << ell) - 1);
}

int64_t sign_extend(uint64_t v, int ell) {
  if (ell >= 64) return static_cast<int64_t>(v);
  uint64_t mask = mask_bw(ell);
  uint64_t sign = uint64_t{1} << (ell - 1);
  v &= mask;
  if (v & sign) return static_cast<int64_t>(v | ~mask);
  return static_cast<int64_t>(v);
}

uint64_t encode_fixed(double x, int ell, int s) {
  int64_t raw = static_cast<int64_t>(llround(x * ldexp(1.0, s)));
  return static_cast<uint64_t>(raw) & mask_bw(ell);
}

double decode_fixed(uint64_t x, int ell, int s) {
  return static_cast<double>(sign_extend(x, ell)) / ldexp(1.0, s);
}

}  // namespace

int main(int argc, char **argv) {
  int party = 0;
  int port = 32000;
  int dim = 1024;
  int ell = 40;
  int scale = 20;
  int seed = 20260514;
  int simple_share = 0;
  int debug_msnzb = 0;
  int debug_stages = 0;
  string address = "127.0.0.1";

  ArgMapping amap;
  amap.arg("r", party, "Role: ALICE=1, BOB=2");
  amap.arg("p", port, "Port number");
  amap.arg("ip", address, "Server IP for BOB");
  amap.arg("N", dim, "Number of rsqrt values");
  amap.arg("ell", ell, "MPC bitwidth");
  amap.arg("s", scale, "MPC fixed-point scale");
  amap.arg("seed", seed, "Deterministic input/share seed");
  amap.arg("simple_share", simple_share, "Use ALICE=x, BOB=0 shares");
  amap.arg("debug_msnzb", debug_msnzb, "Reveal secure msnzb one-hot on ALICE");
  amap.arg("debug_stages", debug_stages, "Reveal rsqrt normalization/LUT stages");
  amap.parse(argc, argv);

  if (party != ALICE && party != BOB) {
    cerr << "party must be 1 (ALICE) or 2 (BOB)" << endl;
    return 1;
  }
  if (ell <= scale + 2) {
    cerr << "ell must leave integer headroom above scale" << endl;
    return 1;
  }

  IOPack iopack(party, port, address);
  OTPack otpack(&iopack, party);
  FPMath fpmath(party, &iopack, &otpack);

  const uint64_t mask = mask_bw(ell);
  const double step = ldexp(1.0, -scale);
  mt19937_64 ref_rng(static_cast<uint64_t>(seed));
  mt19937_64 share_rng(static_cast<uint64_t>(seed) ^ 0xA53C91E5ULL);
  uniform_real_distribution<double> dist(0.0625, 16.0);

  vector<double> x_real(dim);
  vector<uint64_t> x_plain(dim), x_alice_share(dim), x_bob_share(dim);
  for (int i = 0; i < dim; i++) {
    if (i == 0) {
      x_real[i] = 1.0;
    } else if (i == 1) {
      x_real[i] = 0.25;
    } else if (i == 2) {
      x_real[i] = 4.0;
    } else if (i == 3) {
      x_real[i] = 0.0625;
    } else {
      x_real[i] = dist(ref_rng);
    }
    x_plain[i] = encode_fixed(x_real[i], ell, scale);
    uint64_t r = share_rng() & mask;
    if (simple_share != 0) {
      x_alice_share[i] = x_plain[i];
      x_bob_share[i] = 0;
    } else {
      x_alice_share[i] = r;
      x_bob_share[i] = (x_plain[i] - r) & mask;
    }
  }

  FixArray x_a = fpmath.fix->input(ALICE, dim, x_alice_share.data(), true,
                                   ell, scale);
  FixArray x_b = fpmath.fix->input(BOB, dim, x_bob_share.data(), true,
                                   ell, scale);
  FixArray x = fpmath.fix->add(x_a, x_b);
  FixArray x_public = fpmath.fix->output(ALICE, x);
  if (party == ALICE) {
    cout << "[RSQRT_TEST] input check:" << endl;
    for (int i = 0; i < min(dim, 4); i++) {
      cout << "  x[" << i << "]=" << decode_fixed(x_public.data[i], ell, scale)
           << " ref=" << decode_fixed(x_plain[i], ell, scale) << endl;
    }
  }
  if (debug_msnzb != 0) {
    FixArray x_red = fpmath.fix->reduce(x, ell - 1);
    vector<FixArray> one_hot = fpmath.fix->msnzb_one_hot(x_red, ell - 1);
    if (party == ALICE) {
      cout << "[RSQRT_TEST] msnzb check:" << endl;
    }
    for (int bit = 0; bit < ell - 1; bit++) {
      FixArray bit_public = fpmath.fix->output(ALICE, one_hot[bit]);
      if (party == ALICE) {
        for (int i = 0; i < min(dim, 4); i++) {
          if ((bit_public.data[i] & 1ULL) != 0) {
            cout << "  x[" << i << "] msnzb=" << bit << endl;
          }
        }
      }
    }
  }
  if (debug_stages != 0) {
    constexpr int kSqrtLookupScale = 2;
    int m = (scale <= 14) ? static_cast<int>(ceil(scale / 2.0))
                          : static_cast<int>(ceil(ceil(scale / 2.0) / 2.0));
    int bw_adjust = ell - 1;
    int y_bw = m + kSqrtLookupScale + 2;
    int y_scale = m + kSqrtLookupScale;
    uint64_t adjust_mask = mask_bw(bw_adjust);
    uint64_t m_mask = (uint64_t{1} << m) - 1;
    uint64_t y_mask = (uint64_t{1} << y_bw) - 1;

    vector<uint8_t> msnzb_bool(static_cast<size_t>(dim) * bw_adjust);
    vector<uint64_t> msnzb_arith(static_cast<size_t>(dim) * bw_adjust);
    fpmath.math->aux->msnzb_one_hot(x.data, msnzb_bool.data(), bw_adjust, dim);
    fpmath.math->aux->B2A(msnzb_bool.data(), msnzb_arith.data(),
                          dim * bw_adjust, bw_adjust);

    vector<uint64_t> adjust(dim), exp_parity(dim);
    for (int i = 0; i < dim; i++) {
      adjust[i] = 0;
      exp_parity[i] = 0;
      for (int bit = 0; bit < bw_adjust; bit++) {
        adjust[i] += (uint64_t{1} << (ell - 2 - bit)) *
                     msnzb_arith[static_cast<size_t>(i) * bw_adjust + bit];
        if (((bit - scale) & 1) != 0) {
          exp_parity[i] ^= msnzb_bool[static_cast<size_t>(i) * bw_adjust + bit];
        }
      }
      adjust[i] &= adjust_mask;
      exp_parity[i] &= 1;
    }

    vector<uint64_t> adjusted_x(dim), adjusted_x_m(dim);
    vector<uint64_t> x_adjust_ring(dim), shifted_x(dim), selected_shifted_x(dim);
    fill(adjusted_x.begin(), adjusted_x.end(), 0);
    for (int i = 0; i < dim; i++) x_adjust_ring[i] = x.data[i] & adjust_mask;
    for (int bit = 0; bit < bw_adjust; bit++) {
      int shift = ell - 2 - bit;
      vector<uint8_t> one_hot_bit(dim);
      for (int i = 0; i < dim; i++) {
        shifted_x[i] = (x_adjust_ring[i] << shift) & adjust_mask;
        one_hot_bit[i] = msnzb_bool[static_cast<size_t>(i) * bw_adjust + bit];
      }
      fpmath.math->aux->multiplexer(one_hot_bit.data(), shifted_x.data(),
                                    selected_shifted_x.data(), dim,
                                    bw_adjust, bw_adjust);
      for (int i = 0; i < dim; i++) {
        adjusted_x[i] = (adjusted_x[i] + selected_shifted_x[i]) & adjust_mask;
      }
    }
    vector<uint64_t> adjusted_x_no_msb(dim);
    uint64_t adjusted_x_no_msb_mask = mask_bw(ell - 2);
    for (int i = 0; i < dim; i++) {
      adjusted_x_no_msb[i] = adjusted_x[i] & adjusted_x_no_msb_mask;
    }
    fpmath.math->trunc->truncate_and_reduce(dim, adjusted_x_no_msb.data(),
                                            adjusted_x_m.data(),
                                            ell - m - 2, ell - 2);

    vector<uint64_t> Y(dim);
    if (party == ALICE) {
      vector<vector<uint64_t>> spec_store(dim, vector<uint64_t>(1ULL << (m + 1)));
      vector<uint64_t *> spec(dim);
      PRG128 prg;
      prg.random_data(Y.data(), dim * sizeof(uint64_t));
      for (int i = 0; i < dim; i++) {
        Y[i] &= y_mask;
        spec[i] = spec_store[i].data();
        for (int choice = 0; choice < (1 << (m + 1)); choice++) {
          int idx = (adjusted_x_m[i] + (choice >> 1)) & m_mask;
          int parity = (exp_parity[i] ^ (choice & 1)) & 1;
          double u = (1.0 + static_cast<double>(idx) / static_cast<double>(1 << m)) *
                     (1 << parity);
          uint64_t val = static_cast<uint64_t>((1.0 / sqrt(u)) *
                                               static_cast<double>(uint64_t{1} << y_scale));
          spec[i][choice] = (val - Y[i]) & y_mask;
        }
      }
      fpmath.math->aux->lookup_table<uint64_t>(spec.data(), nullptr, nullptr,
                                               dim, m + 1, y_bw);
    } else {
      vector<uint64_t> lut_in(dim);
      for (int i = 0; i < dim; i++) {
        lut_in[i] = ((adjusted_x_m[i] & m_mask) << 1) | (exp_parity[i] & 1);
      }
      fpmath.math->aux->lookup_table<uint64_t>(nullptr, lut_in.data(),
                                               Y.data(), dim, m + 1, y_bw);
    }

    auto reveal_fix = [&](const vector<uint64_t> &raw, int bw, int s,
                          const char *name, bool signed_value) {
      FixArray arr(party, dim, signed_value, bw, s);
      for (int i = 0; i < dim; i++) arr.data[i] = raw[i] & mask_bw(bw);
      FixArray pub = fpmath.fix->output(ALICE, arr);
      if (party == ALICE) {
        cout << "[RSQRT_TEST] " << name << ":" << endl;
        for (int i = 0; i < min(dim, 4); i++) {
          double v = signed_value
                         ? decode_fixed(pub.data[i], bw, s)
                         : static_cast<double>(pub.data[i] & mask_bw(bw)) /
                               ldexp(1.0, s);
          cout << "  [" << i << "]=" << v << " raw="
               << (pub.data[i] & mask_bw(bw)) << endl;
        }
      }
    };
    reveal_fix(adjust, bw_adjust, 0, "adjust", false);
    reveal_fix(exp_parity, 1, 0, "exp_parity", false);
    reveal_fix(adjusted_x_no_msb, ell - 2, ell - 2,
               "adjusted_x_no_msb", false);
    reveal_fix(adjusted_x_m, m, m, "adjusted_x_m", false);
    reveal_fix(Y, y_bw, y_scale, "lut_Y_initial", false);

    vector<uint64_t> mul_a(dim), mul_b(dim), mul_c(dim);
    uint64_t mul_mask = mask_bw(y_bw);
    for (int i = 0; i < dim; i++) {
      mul_a[i] = (party == ALICE ? (uint64_t{1} << y_scale) : 0) & mul_mask;
      mul_b[i] = (party == ALICE ? (uint64_t{1} << y_scale) : 0) & mul_mask;
    }
    fpmath.math->mult->hadamard_product(dim, mul_a.data(), mul_b.data(),
                                        mul_c.data(), y_bw, y_bw,
                                        2 * y_scale + 1, false, false,
                                        MultMode::None);
    reveal_fix(mul_c, 2 * y_scale + 1, 2 * y_scale,
               "mul_1_by_1_unsigned", false);

    vector<uint64_t> rand_a(dim), rand_b(dim);
    mt19937_64 dbg_rng(12345);
    for (int i = 0; i < dim; i++) {
      uint64_t r = dbg_rng() & mul_mask;
      rand_a[i] = (party == ALICE ? r : ((uint64_t{1} << y_scale) - r) & mul_mask);
      r = dbg_rng() & mul_mask;
      rand_b[i] = (party == ALICE ? r : ((uint64_t{1} << y_scale) - r) & mul_mask);
    }
    fpmath.math->mult->hadamard_product(dim, rand_a.data(), rand_b.data(),
                                        mul_c.data(), y_bw, y_bw,
                                        2 * y_scale + 1, false, false,
                                        MultMode::None);
    reveal_fix(mul_c, 2 * y_scale + 1, 2 * y_scale,
               "mul_random_share_1_by_1_unsigned", false);

    vector<uint64_t> b_prev(dim), y_sq(dim), b_curr(dim), y_curr(dim),
        x_curr_dbg(dim), sqrt_adjust(dim), final_raw(dim);
    fpmath.math->trunc->truncate_and_reduce(dim, adjusted_x.data(),
                                            b_prev.data(), ell - 2 - scale,
                                            ell);
    reveal_fix(b_prev, scale + 2, scale, "b_prev", false);

    fpmath.math->mult->hadamard_product(dim, Y.data(), Y.data(), y_sq.data(),
                                        y_bw, y_bw,
                                        2 * m + 2 * kSqrtLookupScale + 1,
                                        false, false, MultMode::None);
    reveal_fix(y_sq, 2 * m + 2 * kSqrtLookupScale + 1,
               2 * m + 2 * kSqrtLookupScale, "Y_sq", false);
    fpmath.math->mult->hadamard_product(dim, Y.data(), Y.data(), y_sq.data(),
                                        y_bw, y_bw,
                                        2 * m + 2 * kSqrtLookupScale + 1,
                                        true, true, MultMode::None);
    reveal_fix(y_sq, 2 * m + 2 * kSqrtLookupScale + 1,
               2 * m + 2 * kSqrtLookupScale, "Y_sq_signed", false);

    vector<uint64_t> tmp_mul(dim);
    fpmath.math->mult->hadamard_product(
        dim, y_sq.data(), b_prev.data(), tmp_mul.data(),
        2 * m + 2 * kSqrtLookupScale + 1, scale + 2,
        2 * m + 2 * kSqrtLookupScale + scale + 2, false, false,
        MultMode::None);
    fpmath.math->trunc->truncate_and_reduce(
        dim, tmp_mul.data(), b_curr.data(), 2 * m + 2 * kSqrtLookupScale,
        2 * m + 2 * kSqrtLookupScale + scale + 2);
    reveal_fix(b_curr, scale + 2, scale, "b_curr", false);

    uint64_t b_mask_dbg = mask_bw(scale + 2);
    for (int i = 0; i < dim; i++) {
      y_curr[i] = ((party == ALICE ? (3ULL << scale) : 0) - b_curr[i]) &
                  b_mask_dbg;
    }
    reveal_fix(y_curr, scale + 2, scale + 1, "Y_curr", false);

    fpmath.math->mult->hadamard_product(
        dim, Y.data(), y_curr.data(), tmp_mul.data(), y_bw, scale + 2,
        scale + m + kSqrtLookupScale + 2, false, false, MultMode::None);
    fpmath.math->trunc->truncate_and_reduce(
        dim, tmp_mul.data(), x_curr_dbg.data(), m + kSqrtLookupScale + 1,
        scale + m + kSqrtLookupScale + 2);
    reveal_fix(x_curr_dbg, scale + 1, scale, "x_curr_iter0", false);

    int sqrt_adjust_scale = static_cast<int>(floor((ell - 1 - scale) / 2.0));
    uint64_t sqrt_adjust_mask = mask_bw(ell / 2);
    for (int i = 0; i < dim; i++) {
      sqrt_adjust[i] = 0;
      for (int bit = 0; bit < bw_adjust; bit++) {
        int sh = static_cast<int>(floor((scale - bit + 1) / 2.0)) +
                 sqrt_adjust_scale;
        if (sh >= 0) {
          sqrt_adjust[i] += (uint64_t{1} << sh) *
                            msnzb_arith[static_cast<size_t>(i) * bw_adjust + bit];
        }
      }
      sqrt_adjust[i] &= sqrt_adjust_mask;
    }
    reveal_fix(sqrt_adjust, ell / 2, sqrt_adjust_scale,
               "sqrt_adjust", false);
    fpmath.math->mult->hadamard_product(
        dim, x_curr_dbg.data(), sqrt_adjust.data(), tmp_mul.data(),
        scale + 1, ell / 2, scale + 1 + ell / 2, false, false,
        MultMode::None);
    fpmath.math->trunc->truncate_and_reduce(dim, tmp_mul.data(),
                                            final_raw.data(),
                                            sqrt_adjust_scale,
                                            scale + 1 + ell / 2);
    reveal_fix(final_raw, scale + 1 + ell / 2 - sqrt_adjust_scale, scale,
               "final_after_adjust", false);
  }
  auto start = clock_start();
  FixArray y = fpmath.sqrt(x, /*recp_sqrt=*/true);
  long long elapsed_us = time_from(start);

  FixArray y_public = fpmath.fix->output(ALICE, y);

  if (party == ALICE) {
    double mse = 0.0;
    double max_abs_err = 0.0;
    double max_ulp_err = 0.0;
    int worst = -1;
    vector<double> abs_errs;
    abs_errs.reserve(dim);
    for (int i = 0; i < dim; i++) {
      double got = decode_fixed(y_public.data[i], ell, scale);
      double xq = decode_fixed(x_plain[i], ell, scale);
      double want = 1.0 / sqrt(max(xq, step));
      double err = got - want;
      double abs_err = fabs(err);
      double ulp_err = abs_err * ldexp(1.0, scale);
      mse += err * err;
      abs_errs.push_back(abs_err);
      if (abs_err > max_abs_err) {
        max_abs_err = abs_err;
        max_ulp_err = ulp_err;
        worst = i;
      }
    }
    mse /= dim;
    sort(abs_errs.begin(), abs_errs.end());
    auto pct = [&](double p) {
      size_t idx = min<size_t>(
          abs_errs.size() - 1,
          static_cast<size_t>(llround(p * static_cast<double>(abs_errs.size() - 1))));
      return abs_errs[idx];
    };

    cout << "[RSQRT_TEST] party=ALICE N=" << dim
         << " ell=" << ell << " s=" << scale
         << " simple_share=" << simple_share << endl;
    cout << "[RSQRT_TEST] first values:" << endl;
    for (int i = 0; i < min(dim, 8); i++) {
      double got = decode_fixed(y_public.data[i], ell, scale);
      double xq = decode_fixed(x_plain[i], ell, scale);
      double want = 1.0 / sqrt(max(xq, step));
      cout << "  [" << i << "] x=" << xq
           << " rsqrt=" << got
           << " ref=" << want
           << " err=" << (got - want) << endl;
    }
    cout << "[RSQRT_TEST] DONE"
         << " rmse=" << sqrt(mse)
         << " max_abs_err=" << max_abs_err
         << " max_ulp_err=" << max_ulp_err
         << " p50=" << pct(0.50)
         << " p90=" << pct(0.90)
         << " p99=" << pct(0.99)
         << " worst_idx=" << worst
         << " time_ms=" << (elapsed_us / 1000.0)
         << " comm_bytes=" << iopack.get_comm()
         << " rounds=" << iopack.get_rounds()
         << endl;
  }

  return 0;
}
