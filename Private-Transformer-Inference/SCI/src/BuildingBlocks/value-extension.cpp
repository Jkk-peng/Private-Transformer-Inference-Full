/*
Authors: Mayank Rathee
Copyright:
Copyright (c) 2021 Microsoft Research
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include "BuildingBlocks/value-extension.h"

using namespace std;
using namespace sci;

XTProtocol::XTProtocol(int party, IOPack *iopack, OTPack *otpack) {
  this->party = party;
  this->iopack = iopack;
  this->otpack = otpack;
  this->aux = new AuxProtocols(party, iopack, otpack);
  this->millionaire = this->aux->mill;
  this->triple_gen = this->millionaire->triple_gen;
}

XTProtocol::~XTProtocol() { delete aux; };

void XTProtocol::z_extend(int32_t dim, uint64_t *inA, uint64_t *outB,
                          int32_t bwA, int32_t bwB, uint8_t *msbA) {
  if (bwA == bwB) {
    memcpy(outB, inA, sizeof(uint64_t) * dim);
    return;
  }
  assert(bwB > bwA && "Extended bitwidth should be > original");
  uint64_t mask_bwA = (bwA == 64 ? -1 : ((1ULL << bwA) - 1));
  uint64_t mask_bwB = (bwB == 64 ? -1 : ((1ULL << bwB) - 1));
  uint8_t *wrap = new uint8_t[dim];

  if (msbA != nullptr) {
    this->aux->MSB_to_Wrap(inA, msbA, wrap, dim, bwA);
  } else {
    this->aux->wrap_computation(inA, wrap, dim, bwA);
  }

  uint64_t *arith_wrap = new uint64_t[dim];
  this->aux->B2A(wrap, arith_wrap, dim, (bwB - bwA));

  for (int i = 0; i < dim; i++) {
    outB[i] = ((inA[i] & mask_bwA) - (1ULL << bwA) * arith_wrap[i]) & mask_bwB;
  }

  delete[] wrap;
  delete[] arith_wrap;
}

void XTProtocol::s_extend(int32_t dim, uint64_t *inA, uint64_t *outB,
                          int32_t bwA, int32_t bwB, uint8_t *msbA) {
  if (bwA == bwB) {
    memcpy(outB, inA, sizeof(uint64_t) * dim);
    return;
  }
  assert(bwB > bwA && "Extended bitwidth should be > original");
  uint64_t mask_bwA = (bwA == 64 ? -1 : ((1ULL << bwA) - 1));
  uint64_t mask_bwB = (bwB == 64 ? -1 : ((1ULL << bwB) - 1));

  uint64_t *mapped_inA = new uint64_t[dim];
  uint64_t *mapped_outB = new uint64_t[dim];
  if (party ==sci::ALICE) {
    for (int i = 0; i < dim; i++) {
      mapped_inA[i] = (inA[i] + (1ULL << (bwA - 1))) & mask_bwA;
    }
  } else { // BOB
    for (int i = 0; i < dim; i++) {
      mapped_inA[i] = inA[i];
    }
  }

  uint8_t *tmp_msbA = nullptr;
  if (msbA != nullptr) {
    tmp_msbA = new uint8_t[dim];
    for (int i = 0; i < dim; i++) {
      tmp_msbA[i] = (party ==sci::ALICE ? msbA[i] ^ 1 : msbA[i]);
    }
  }
  this->z_extend(dim, mapped_inA, mapped_outB, bwA, bwB, tmp_msbA);
  if (msbA != nullptr) {
    delete[] tmp_msbA;
  }

  if (party ==sci::ALICE) {
    for (int i = 0; i < dim; i++) {
      outB[i] = (mapped_outB[i] - (1ULL << (bwA - 1))) & mask_bwB;
    }
  } else { // BOB
    for (int i = 0; i < dim; i++) {
      outB[i] = (mapped_outB[i]) & mask_bwB;
    }
  }
  delete[] mapped_inA;
  delete[] mapped_outB;
}

// prime to ring, BumbleBee §V.B Π_Z2R.  Given XOR shares (a_i, b_i) with
//   (a_i + b_i) mod Q == x_i ∈ [0, Q),
// produce arithmetic shares (outB_a[i], outB_b[i]) such that
//   (outB_a[i] + outB_b[i]) mod 2^bwB == x_i.
//
// The construction is:  outB_party = (inA_party mod Q) - Q * arith_pwrap_party,
// where ``pwrap`` is the PRIME-WRAP indicator
//   pwrap = 1 iff inA_a + inA_b >= Q in integer arithmetic.
// Per-party shares of pwrap arrive as ARITHMETIC shares mod 2^bwB so that
// summation cancels the Q term cleanly without an off-by-Q error on the
// ``both wrap_share = 1`` branch (which is what bit us before the B2A fix).
//
// HISTORY OF BUG FIXES:
//
// 1. The ORIGINAL BumbleBee impl (and the version checked in here) used
//    MSB_to_Wrap(inA, msbA=0, ...) which computes the RING-WRAP at ell=bwB
//    GIVEN the XOR-shared MSB of (inA_a+inA_b).  With msbA pinned to 0
//    the function silently assumed the shared MSB is 0 -- a valid
//    assumption ONLY when Q < 2^(bwB-1), so that any inA in [0,Q) has
//    bit (bwB-1) = 0.  For our CKKS prime Q ≈ 2^60 - 1.3e7 with bwB = 60,
//    the assumption is VIOLATED for ~50% of the encoded coefs, causing
//    MSB_to_Wrap to return an arbitrary wrap value and z_prime2ring to
//    return shares that differ from the desired sum by a per-coef offset
//    of -Q (mod 2^bwB).  Empirically this manifested as the [VERIFY-LN-
//    SHARES] recovery sum being ~Q ≈ 2.3e+11 above the truth on every
//    affected coefficient (matches the residual we saw after the B2A fix).
//
// 2. The ORIGINAL impl also treated the boolean XOR-shared wrap bit as if
//    it were an arithmetic share when computing ``Q * wrap[i]``.  When
//    wrap_a XOR wrap_b = 0 but both happened to be 1 (probability 0.5 per
//    coefficient when the true wrap indicator is 0), per-party
//    ``inA - Q * 1`` mod 2^bwB makes the integer sum (a + b) - 2Q instead
//    of the desired (a + b) - 0Q, introducing a per-coef offset of
//    2(2^bwB - Q).  This was already fixed in a previous round by routing
//    the bit through B2A.
//
// CORRECT IMPLEMENTATION:
//   * Compute the prime-wrap ``pwrap`` directly via the millionaire
//     comparison (aux->wrap_computation_prime) -- exact for any Q ≤ 2^bwB.
//   * Convert the boolean XOR-share to an arithmetic share mod 2^bwB via
//     B2A so that  Q * arith_pwrap_a + Q * arith_pwrap_b mod 2^bwB
//                = Q * pwrap_indicator mod 2^bwB.
//   * Subtract from the (mod Q) reduced share.
//
// Note: aux->wrap_computation_prime is ~30% slower than the BumbleBee
// MSB_to_Wrap fast-path because it compares all bwB bits rather than 2.
// For our LN-block use (Q ≈ 2^60) the assumption Q < 2^(bwB-1) is always
// violated, so we unconditionally take the prime-wrap path.  Callers
// holding Q strictly below 2^(bwB-1) (e.g. small primes used elsewhere)
// can still safely use this path -- it only differs from the BumbleBee
// fast-path in cost, not in correctness.
void XTProtocol::z_prime2ring(int32_t dim, uint64_t *inA, uint64_t *outB,
                          uint64_t Q, int32_t bwB) {
  // cout << "log2Q, bwB:" << std::log2(Q) << "," << bwB << endl;
  assert(bwB>=(int32_t)ceil(std::log2(Q)));

  uint64_t mask_bwB = (bwB == 64 ? ~uint64_t{0} : ((1ULL << bwB) - 1ULL));
  uint8_t *pwrap_bool = new uint8_t[dim];

  // Prime-wrap via direct millionaire compare.  Returns XOR-shared bits
  // that are 1 iff (inA_a + inA_b) >= Q (integer arithmetic).
  this->aux->wrap_computation_prime(inA, pwrap_bool, dim, bwB, Q);

  // Convert XOR-shared prime-wrap bits to arithmetic shares mod 2^bwB so
  // that  Q * arith_pwrap_a + Q * arith_pwrap_b mod 2^bwB
  //     = Q * (arith_pwrap_a + arith_pwrap_b) mod 2^bwB
  //     = Q * pwrap_indicator mod 2^bwB
  // exactly.
  uint64_t *arith_pwrap = new uint64_t[dim];
  this->aux->B2A(pwrap_bool, arith_pwrap, dim, bwB);

  for (int i = 0; i < dim; i++) {
    __uint128_t prod = (__uint128_t)Q * (__uint128_t)arith_pwrap[i];
    uint64_t Q_times_pwrap = (uint64_t)(prod & (__uint128_t)mask_bwB);
    outB[i] = ((inA[i] % Q) - Q_times_pwrap) & mask_bwB;
  }

  delete[] arith_pwrap;
  delete[] pwrap_bool;
}

// ----------------------------------------------------------------------
// BLB §C.4 Π_Ext^{q, 2^bwB} -- SIGN-CORRECTED field-to-ring conversion.
//
// z_prime2ring (BumbleBee) outputs share-sum mod 2^bwB = m_unsigned, where
// m_unsigned = encoded_signed if encoded_signed ∈ [0, Q/2)  (positive)
//            = encoded_signed + Q if encoded_signed ∈ [-Q/2, 0)  (negative).
// SiRNN/BLB Π_Ext^{q,2^bwB} requires the SIGNED embedding at ell=bwB:
//   share-sum mod 2^bwB = encoded_signed if positive
//                       = encoded_signed + 2^bwB if negative.
// The two differ by  (2^bwB - Q)  on the negative branch.  Negative-branch
// detection must use the true Z_q signed threshold ceil(Q/2), not the ring
// MSB threshold 2^(bwB-1).  Several CKKS handoffs use Q just below 2^60 and
// then scale up before the slot FFT; coefficients in [ceil(Q/2), 2^(bwB-1))
// are valid negative representatives but have ring MSB=0.  Misclassifying
// those coefficients leaves a (2^bwB-Q) offset that the FFT amplifies into
// slot-level +/-2^(ell-1-s) outliers.
//
// Why this matters: without sign correction the slot-domain noise after
// the local FFT decode is bounded by (2^bwB - Q) · |negative-coef indicator|
// summed over coefs.  For a uniform 50/50 distribution this gives slot
// noise ~(2^bwB - Q) · sqrt(N)/2 ≈ 1.34e7 · 90 ≈ 1.2e9 mod 2^l.  This is
// the residual noise that survived the B2A wrap-share fix, which we now
// eliminate by adding the (2^bwB - Q) correction on the MSB=1 branch.
// ----------------------------------------------------------------------
void XTProtocol::s_prime2ring(int32_t dim, uint64_t *inA, uint64_t *outB,
                          uint64_t Q, int32_t bwB) {
  assert(bwB >= (int32_t)ceil(std::log2((double)Q)));

  // Step 1: BumbleBee unsigned extension.  outB now satisfies
  //   alice_outB[i] + bob_outB[i] (mod 2^bwB) = inA_alice[i] + inA_bob[i] (mod Q)
  // (assuming inA was a valid Z_q sharing).
  this->z_prime2ring(dim, inA, outB, Q, bwB);

  // Q == 2^bwB ⇒ unsigned and signed embeddings coincide (correction
  // would be (2^bwB - Q) = 0).  This case can only arise for bwB ≤ 63
  // since uint64 cannot represent 2^64.
  if (bwB <= 63 && Q == (1ULL << bwB)) {
    return;
  }

  uint64_t mask_bwB = (bwB == 64 ? ~uint64_t{0} : ((1ULL << bwB) - 1ULL));

  // Step 2: compute the exact signed-negative predicate
  //   neg = (m_unsigned >= ceil(Q/2)).
  // Subtract ceil(Q/2) from Alice's arithmetic share and take the MSB of the
  // shifted value.  Because m_unsigned is in [0,Q), the shifted value is
  // negative iff m_unsigned < ceil(Q/2); flipping Alice's XOR share gives the
  // desired negative-branch bit.
  const uint64_t signed_threshold = (Q >> 1) + (Q & 1ULL);
  uint64_t *shifted = new uint64_t[dim];
  for (int i = 0; i < dim; i++) {
    shifted[i] = outB[i];
    if (party == sci::ALICE) {
      shifted[i] = (shifted[i] - signed_threshold) & mask_bwB;
    }
  }
  uint8_t *neg_bool = new uint8_t[dim];
  this->aux->MSB(shifted, neg_bool, dim, bwB);
  if (party == sci::ALICE) {
    for (int i = 0; i < dim; i++) neg_bool[i] ^= 1;
  }
  delete[] shifted;

  // Step 3: convert the negative predicate to ARITHMETIC shares at ell=bwB.
  uint64_t *arith_neg = new uint64_t[dim];
  this->aux->B2A(neg_bool, arith_neg, dim, bwB);

  // Step 4: add (2^bwB - Q) * arith_neg to each share.  In integer terms:
  //   alice_share + bob_share gains (2^bwB - Q) * neg_indicator (mod 2^bwB),
  // which converts the unsigned-Z_q embedding to the signed embedding at
  // ell=bwB on the MSB=1 branch and is a no-op on the MSB=0 branch.
  // 2^bwB - Q (mod 2^bwB).  For bwB=64 we use the identity
  //   (2^64 - Q) mod 2^64 = (~Q + 1) on uint64.
  uint64_t two_bwB_minus_Q;
  if (bwB == 64) {
    two_bwB_minus_Q = (~Q) + 1ULL;
  } else {
    two_bwB_minus_Q = ((1ULL << bwB) - Q);
  }
  for (int i = 0; i < dim; i++) {
    __uint128_t prod = (__uint128_t)two_bwB_minus_Q * (__uint128_t)arith_neg[i];
    uint64_t corr = (uint64_t)(prod & (__uint128_t)mask_bwB);
    outB[i] = (outB[i] + corr) & mask_bwB;
  }

  delete[] arith_neg;
  delete[] neg_bool;
}
