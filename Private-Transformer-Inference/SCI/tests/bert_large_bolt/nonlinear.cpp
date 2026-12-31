#include "nonlinear.h"
#include <cstdlib>
#include <stdexcept>

namespace {
int blb_env_int_local(const char *name, int fallback) {
  const char *env = std::getenv(name);
  if (env == nullptr || env[0] == '\0') return fallback;
  char *end = nullptr;
  long value = std::strtol(env, &end, 10);
  if (end == env) return fallback;
  return (int)value;
}

int blb_ring_ext_ell(int bitwidth) {
  int bit_ext = blb_env_int_local("BLB_MPC_EXT_ELL", 64);
  if (bit_ext < bitwidth) bit_ext = bitwidth;
  if (bit_ext > 64) bit_ext = 64;
  return bit_ext;
}
}

NonLinear::NonLinear(int party, string address, int port){
    this->party = party;
    this->address = address;
    this->port = port;

    for(int i = 0; i < MAX_THREADS; ++i){
        this->iopackArr[i] = new IOPack(party, port + i, address);
        if (i & 1) {
            this->otpackArr[i] = new OTPack(iopackArr[i], 3 - party);
            this->fpmath[i] = new FPMath(3 - party, iopackArr[i], otpackArr[i]);
        } else {
            this->otpackArr[i] = new OTPack(iopackArr[i], party);
            this->fpmath[i] = new FPMath(party, iopackArr[i], otpackArr[i]);
        }
    }
}

NonLinear::NonLinear(){}

NonLinear::~NonLinear(){
  for (int i = 0; i < MAX_THREADS; i++) {
    // delete this->iopackArr[i];
    // delete this->otpackArr[i];
    // delete this->fpmath[i];
  }
}

void softmax_thread(int tid, int party, uint64_t *x, uint64_t *y, uint64_t* l, int num_ops, int array_size, int ell, int s, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  vector<FixArray> input_array;
  for(int i = 0; i < num_ops; i++){
    input_array.push_back(fpmath->fix->input(this_party, array_size, &x[i*array_size], true, ell, s));
  }

  vector<FixArray> output_array;
  FixArray l_short;
  tie(output_array, l_short) = fpmath->softmax_fix(input_array);
  for(int i = 0; i < num_ops; i++){
    memcpy(&y[i*array_size], output_array[i].data, array_size * sizeof(uint64_t));
  }

  memcpy(l, l_short.data, num_ops*array_size * sizeof(uint64_t));
}

void NonLinear::softmax(int nthreads, uint64_t* input, uint64_t* output, uint64_t* l, int dim, int array_size, int ell, int s){
    std::thread threads[nthreads];
    int chunk_size = dim / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = dim - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                softmax_thread, 
                i, 
                party, 
                &input[offset*array_size], 
                &output[offset*array_size], 
                &l[offset*array_size], 
                lnum_ops,
                array_size,
                ell,
                s,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

void softmax_irons_thread(int tid, int party, uint64_t *x, uint64_t *y, int num_ops, int array_size, int ell, int s, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  vector<FixArray> input_array;
  for(int i = 0; i < num_ops; i++){
    input_array.push_back(fpmath->fix->input(this_party, array_size, &x[i*array_size], true, ell, s));
  }
  vector<FixArray> output_array = fpmath->softmax_fix_iron_1(input_array);
  for(int i = 0; i < num_ops; i++){
    memcpy(&y[i*array_size], output_array[i].data, array_size * sizeof(uint64_t));
  }
}

void NonLinear::softmax_iron(int nthreads, uint64_t* input, uint64_t* output, int dim, int array_size, int ell, int s){
    std::thread threads[nthreads];
    int chunk_size = dim / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = dim - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                softmax_irons_thread, 
                i, 
                party, 
                &input[offset*array_size], 
                &output[offset*array_size], 
                lnum_ops,
                array_size,
                ell,
                s,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

void layer_norm_thread(int tid, int party, uint64_t *x, uint64_t *y, uint64_t *w, uint64_t *b, int num_ops, int array_size, int ell, int s, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  vector<FixArray> input_array;
  for(int i = 0; i < num_ops; i++){
    FixArray input = fpmath->fix->input(this_party, array_size, &x[i*array_size], true, ell, s);
    // input = fpmath->fix->right_shift(input, 4);
    // input = fpmath->fix->extend(input, ell);
    input_array.push_back(input);
  }
  FixArray w_array = fpmath->fix->input(this_party, num_ops*array_size, w, true, ell, s);
  FixArray b_array = fpmath->fix->input(this_party, num_ops*array_size, b, true, ell, s);
  vector<FixArray> output_array = fpmath->layer_norm_fix(input_array, w_array, b_array);
  for(int i = 0; i < num_ops; i++){
    memcpy(&y[i*array_size], output_array[i].data, array_size * sizeof(uint64_t));
  }
}

void NonLinear::layer_norm(int nthreads, uint64_t* input, uint64_t* output, uint64_t* weight, uint64_t* bias, int dim, int array_size, int ell, int s){
    std::thread threads[nthreads];
    int chunk_size = dim / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = dim - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                layer_norm_thread, 
                i, 
                party, 
                &input[offset*array_size], 
                &output[offset*array_size], 
                &weight[offset*array_size], 
                &bias[offset*array_size], 
                lnum_ops,
                array_size,
                ell,
                s,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

void gelu_thread(int tid, int party, uint64_t *x, uint64_t *y, int num_ops, int ell, int s, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  FixArray input = fpmath->fix->input(this_party, num_ops, x, true, ell, s);
  FixArray output = fpmath->gelu_approx_2(input);
  // output = fpmath->fix->extend(output, 64);
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}

void NonLinear::gelu(int nthreads, uint64_t* input, uint64_t* output, int size, int ell, int s){
    std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                gelu_thread, 
                i, 
                party, 
                &input[offset], 
                &output[offset], 
                lnum_ops,
                ell,
                s,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

void gelu_iron_thread(int tid, int party, uint64_t *x, uint64_t *y, int num_ops, int ell, int s, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  FixArray input = fpmath->fix->input(this_party, num_ops, x, true, ell, s);
  FixArray output = fpmath->gelu_iron(input);
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}

void NonLinear::gelu_iron(int nthreads, uint64_t* input, uint64_t* output, int size, int ell, int s){
    std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                gelu_iron_thread, 
                i, 
                party, 
                &input[offset], 
                &output[offset], 
                lnum_ops,
                ell,
                s,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

void tanh_thread(int tid, int party, uint64_t *x, uint64_t *y, int num_ops, int ell, int s, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  FixArray input = fpmath->fix->input(this_party, num_ops, x, true, ell, s);
  FixArray output = fpmath->tanh_approx(input);
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}

void NonLinear::tanh(int nthreads, uint64_t* input, uint64_t* output, int size, int ell, int s){
    std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                tanh_thread, 
                i, 
                party, 
                &input[offset], 
                &output[offset], 
                lnum_ops,
                ell,
                s,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

void tanh_iron_thread(int tid, int party, uint64_t *x, uint64_t *y, int num_ops, int ell, int s, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  FixArray input = fpmath->fix->input(this_party, num_ops, x, true, ell, s);
  FixArray output = fpmath->tanh_iron(input);
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}

void NonLinear::tanh_iron(int nthreads, uint64_t* input, uint64_t* output, int size, int ell, int s){
    std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                tanh_iron_thread, 
                i, 
                party, 
                &input[offset], 
                &output[offset], 
                lnum_ops,
                ell,
                s,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

// he to ss
void gt_p_sub_thread(int tid, int party, uint64_t *x, uint64_t p, uint64_t *y, int num_ops, int ell, int s_in, int s_out, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  // if input > p, then sub p
  // sub p/2 anyway
  FixArray input = fpmath->fix->input(this_party, num_ops, x, true, ell, s_in);
  FixArray p_array = fpmath->fix->input(sci::PUBLIC, num_ops, p, true, ell, s_in);
  FixArray p_2_array = fpmath->fix->input(sci::PUBLIC, num_ops, (p-1)/2, true, ell, s_in);
  FixArray output = fpmath->gt_p_sub(input, p_array);
  output = fpmath->fix->sub(output, p_2_array);

  // FixArray input = fpmath->fix->input(this_party, num_ops, x, false, 29, s_in);
  // FixArray output = fpmath->fix->extend(input, ell);
  // output.signed_ = true;
  // FixArray p_2_array = fpmath->fix->input(sci::PUBLIC, num_ops, (p-1)/2, true, ell, s_in);
  // output = fpmath->fix->sub(output, p_2_array);

  if(s_in > s_out){
    output = fpmath->fix->right_shift(output, s_in - s_out);
  } else if(s_in < s_out){
    output = fpmath->fix->mul(output, 1<<(s_out - s_in));
  }
  
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}

// he to ss
void gt_p_sub_part1_thread(int tid, int party, uint64_t *x, uint64_t p, uint64_t *y, int num_ops, int ell, int s_in, int s_out, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  // if input > p, then sub p
  // sub p/2 anyway
  FixArray input = fpmath->fix->input(this_party, num_ops, x, true, ell, s_in);
  FixArray p_array = fpmath->fix->input(sci::PUBLIC, num_ops, p, true, ell, s_in);
  FixArray p_2_array = fpmath->fix->input(sci::PUBLIC, num_ops, (p-1)/2, true, ell, s_in);
  FixArray output = fpmath->gt_p_sub(input, p_array);
  output = fpmath->fix->sub(output, p_2_array);

  // FixArray input = fpmath->fix->input(this_party, num_ops, x, false, 29, s_in);
  // FixArray output = fpmath->fix->extend(input, ell);
  // output.signed_ = true;
  // FixArray p_2_array = fpmath->fix->input(sci::PUBLIC, num_ops, (p-1)/2, true, ell, s_in);
  // output = fpmath->fix->sub(output, p_2_array);
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}

// he to ss
void gt_p_sub_part2_thread(int tid, int party, uint64_t* x, uint64_t *y, int num_ops, int ell, int s_in, int s_out, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  FixArray output = fpmath->fix->input(this_party, num_ops, x, true, ell, s_in);
  if(s_in > s_out){
    output = fpmath->fix->right_shift(output, s_in - s_out);
  } else if(s_in < s_out){
    output = fpmath->fix->mul(output, 1<<(s_out - s_in));
  }
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}

void field_to_ring_thread(int tid, int party, uint64_t *x, uint64_t p, uint64_t *y, int num_ops, int b_out, int s_in, int s_out, FPMath *fpmath) {
  int this_party = fpmath->party;
  // if input > p, then sub p
  // sub p/2 anyway
  uint64_t b_in = (uint64_t)ceil(log2(p));
  // cout << "in field_to_ring, b_out, s_in, s_out:" << b_out << "," << s_in << "," << s_out << endl;
  FixArray input = fpmath->fix->input(this_party, num_ops, x, false, b_in, s_in);

  // bolt
  // FixArray p_array = fpmath->fix->input(sci::PUBLIC, num_ops, p, false, b_in, s_in);
  // FixArray output = fpmath->gt_p_sub(input, p_array);

  //bumblebee
  // BLB §C.4: Π_Ext^{q, 2^⌈log₂q⌉} requires SIGN correction for negative
  // encoded coefficients (see XTProtocol::s_prime2ring).  Mark the input as
  // signed so FixOp::field2ring dispatches to the sign-corrected path.
  // Without this mark, BumbleBee's unsigned z_prime2ring leaves a
  // (2^bwB - Q) per-coef offset on negative coefs which surfaces as
  // ~10^5-10^6 slot-domain noise after the local FFT decode.
  input.signed_ = true;
  FixArray output = fpmath->fix->field2ring(input, p, b_in);
  // field2ring constructs a fresh FixArray and may clear signed_.  The
  // result is already the signed Z_q embedding, so keep the metadata signed
  // before any truncation/right-shift; otherwise SecureML truncation treats
  // negative coefficients as unsigned and can create rare large wrap outliers.
  output.signed_ = true;
  // FixArray output = fpmath->fix->input(this_party, num_ops, x, false, b_out, s_out);
  // BLB §C.4 -- the pre-FFT pipeline supports BOTH narrow targets
  // (b_out <= b_in) and WIDE targets (b_out > b_in).  The wide case is
  // used by the new ckks_to_mpc flow:
  //   step (i)   Π_Ext^{q, 2^b_in} (s_prime2ring) at ell = b_in,
  //              scale = s_in.
  //   step (ii)  scale shift in the b_in-bit ring.
  //   step (iii) extend ell from b_in to b_out via SiRNN signed-extend
  //              (XTProtocol::s_extend).
  // The ``narrow target'' classical path (b_out <= b_in) keeps the
  // existing reduce-then-mask behaviour.
  // FIX: previously this code had `s_in = s_out;` which silently skipped the
  // scale-shift below, leaving `output` with underlying integers at scale 2^s_in
  // but mislabelled at scale 2^s_out, so downstream MPC operations saw values
  // 2^(s_in-s_out) too large. Properly shift the underlying MPC shares now.
  const bool extend_before_scale_up =
      blb_env_int_local("BLB_FIELD2RING_EXTEND_BEFORE_SCALE_UP", 0) != 0;
  const bool wide_scale_up =
      extend_before_scale_up && (s_in < s_out) && (output.ell < b_out);
  if (wide_scale_up) {
    // Diagnostic path only: the historical C4 path scales in the native
    // ceil(log2(Q)) ring and then signed-extends. Extending first changes the
    // two-party share distribution and can break high-scale step8 handoffs.
    output.signed_ = true;
    output = fpmath->fix->extend(output, b_out, /*msb_x=*/nullptr);
  }
  if (s_in > s_out) {
    const int down_shift = s_in - s_out;
    if (blb_env_int_local("BLB_FIELD2RING_TRUNC_RED_THEN_EXT", 0) != 0) {
      // Alternative C4 scale-down: truncate into the reduced ring first,
      // then sign-extend back to the coefficient ring.  This avoids the
      // right_shift wrap_upper comparison path that can create rare large
      // outliers in high-dynamic fused next-Block1 handoffs.
      FixArray shifted(output.party, output.size, output.signed_, output.ell,
                       output.s - down_shift);
      fpmath->fix->trunc->truncate_red_then_ext(
          output.size, output.data, shifted.data, down_shift, output.ell,
          output.signed_, nullptr);
      output = shifted;
    } else {
      // MPC-correct right shift (handles wrap/carry across shares); keeps ell.
      // msb_x = nullptr lets trunc->truncate compute wrap_upper via comparison.
      output = fpmath->fix->right_shift(output, down_shift, nullptr);
    }
  } else if (s_in < s_out) {
    const int up_shift = s_out - s_in;
    if (up_shift >= 64) {
      throw std::invalid_argument(
          "field_to_ring scale-up shift must be < 64 bits");
    }
    output = fpmath->fix->mul(output, uint64_t{1} << up_shift);
  }
  if (output.ell > b_out) {
    // narrow target: reduce mod 2^b_out (was the only supported case before).
    output = fpmath->fix->reduce(output, b_out);
  } else if (output.ell < b_out) {
    // wide target: SiRNN signed-extend the b_in-bit value into the wider
    // b_out-bit ring.  After right_shift the FixArray's signed_ flag may
    // have been cleared by FixOp::field2ring (where it is forced false at
    // construction); force it back to ``true'' so FixOp::extend dispatches
    // the SIGNED path (XTProtocol::s_extend) -- the wide-ring FFT decode
    // requires the upper bits to encode the sign of the underlying value.
    output.signed_ = true;
    output = fpmath->fix->extend(output, b_out, /*msb_x=*/nullptr);
  }
  assert(output.ell == b_out);
  // canonicalise low b_out bits (extend already produces a clean
  // representation but mask is cheap and protects against future changes).
  for(int i=0;i<num_ops;i++){
    output.data[i] = output.data[i] & output.ell_mask();
  }
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}


void ring_to_field_thread(int tid, int party, uint64_t *x, uint64_t p, uint64_t *y, int num_ops, int bitwidth, int s_in, int s_out, FPMath *fpmath) {
  int this_party = fpmath->party;

  
  // bit_in:40, bit_out:64
  // s_in:20, s_out:44

  FixArray input = fpmath->fix->input(this_party, num_ops, x, false, bitwidth, s_in);
  // BLB-FIX: the IFFT path that produces ``x[]`` stores SIGNED int64
  // values into a uint64 field: a "negative" coefficient becomes
  // ``2^64 - |v|`` with all top (64 - bitwidth) bits set to 1. The MPC
  // protocol expects the share to live in ``[0, 2^bitwidth)`` so any
  // bit above bitwidth-1 is noise.  Without a mask, the subsequent
  // ``input.data[i] << (s_out - s_in)`` bleeds those high noise bits
  // through 2^64 wrap-around, ``% p`` then sees ``≈ 2^64 mod p`` (~2^57
  // for BLB's ~2^58 LN prime) rather than the intended scale-shifted
  // small integer, which shows up as ~10^17-magnitude shares and
  // ~10^89-magnitude slot values after CKKS encode/decode.
  // Mask explicitly so the share is canonicalised into [0, 2^bitwidth)
  // before any arithmetic that would distort wrap semantics.
  {
    const uint64_t bit_in_mask =
        (bitwidth >= 64) ? ~uint64_t{0}
                         : (((uint64_t)1 << bitwidth) - 1ULL);
    for (int i = 0; i < input.size; i++) {
      input.data[i] &= bit_in_mask;
    }
  }
  // ------------------------------------------------------------------
  // BLB §C.3 (Π_Ext-based) ring-to-field protocol -- correct flow:
  //
  //   1. Shares (a, b) live in Z_2^bitwidth (signed two's-complement),
  //      summing as integers to either m or m + 2^bitwidth (wrap = 0/1).
  //   2. Apply Π_Ext (signed extension via SCI's XTProtocol::s_extend)
  //      to extend (a, b) to (a', b') in Z_2^bit_ext where bit_ext > bitwidth.
  //      After Π_Ext the shares are FRESH-RANDOMISED uniform in Z_2^bit_ext
  //      and a' + b' (as integers) equals m or m + 2^bit_ext, with the
  //      OVERFLOW happening with probability > 1 - 2^(bitwidth - bit_ext).
  //      For our params (bitwidth=40, bit_ext=64) this is > 1 - 2^-24.
  //   3. Both parties locally reduce mod p:  a'' = a' mod p,  b'' = b' mod p.
  //   4. ALICE locally subtracts (2^bit_ext mod p):  a''' = (a'' - 2^bit_ext) mod p.
  //      Then a''' + b'' ≡ m (mod p) with the same wrap probability.
  //   5. (Optional) Scale up to s_out by multiplying every share by
  //      2^(s_out - s_in) mod p in Z_q (no statistical-security cost since
  //      this is just a deterministic scalar multiplication that commutes
  //      with the additive sharing).
  //
  // Why this matters: the previous implementation took a shortcut for
  // s_in < s_out (a local left-shift instead of Π_Ext), which left the
  // shares structured at multiples of 2^k rather than uniform in Z_2^bit_ext.
  // The wrap probability then degenerated to ~|m_unsigned|/2^bitwidth, which
  // is near 0 for inputs centred at 0 (e.g. LN_part2 inputs).  Combined with
  // the unconditional ALICE-side -2^bitwidth offset this produced a constant
  // bias term -2^bitwidth * S(x) (S(x) = 1+x+...+x^(N-1)) in ALICE's
  // plaintext.  Additive combination cancelled it, but ct*ct multiplication
  // squared the imaginary part of S(zeta) into the real part of the slot
  // domain, blowing up the LN_part2 slot values by ~2^21 with a frequency-
  // dependent geometric decay (factor ~9 per slot).  Cf. todo
  // p15_analyze_geometric_decay.  Calling the proper Π_Ext sub-protocol
  // (XTProtocol::s_extend) makes the wrap probability > 1 - 2^-24, so the
  // offset cancels with the protocol's intended statistical security.
  // ------------------------------------------------------------------
  FixArray output;
  // Mark the share as signed: the IFFT-produced coefficients are signed
  // values stored in [0, 2^bitwidth) via two's complement, so extension
  // must be SIGN-aware (s_extend), not zero-extension.
  input.signed_ = true;

  // Extend to the configured MPC conversion ring.  BLB describes ell+40;
  // here the target is explicit and defaults to 64 bits because shares are
  // stored in uint64_t and the caller may choose ell per block.
  uint64_t bit_ext = (uint64_t)blb_ring_ext_ell(bitwidth);

  if (s_in > s_out) {
    // Right-shift before extension: the existing code (correctly) keeps
    // the share in the same ring and just relabels the scale.  Preserve
    // that behaviour, then apply Π_Ext + offset below.
    output = input;
    output.s = output.s - (s_in - s_out);
    output.signed_ = true;
  } else {
    // s_in <= s_out: NO local pre-shift.  Π_Ext below handles the signed
    // extension; the final scale-up to s_out is done in Z_p as a scalar
    // multiplication, which preserves correctness mod p.
    output = input;
  }

  bool did_signed_extend = false;
  if ((int)bit_ext > output.ell) {
    // Π_Ext (XTProtocol::s_extend, dispatched via FixOp::extend because
    // output.signed_ is true).
    output = fpmath->fix->extend(output, (int)bit_ext, /*msb_x=*/nullptr);
    did_signed_extend = true;
  }

  // Step 3: reduce each share modulo p.
  for (int i = 0; i < num_ops; i++) {
    output.data[i] = output.data[i] % p;
  }

  // Step 4: ALICE subtracts 2^bit_ext mod p (the wrap-around offset).
  // This correction belongs to the Z_{2^bit_ext}->Z_p conversion itself,
  // not to the local control-flow event "did this function call extend".
  // In MPC->CKKS the caller may already have lifted the share to bit_ext
  // before the local integer IFFT.  Those shares still live in Z_{2^bit_ext}
  // and still wrap by +2^bit_ext with overwhelming probability, so skipping
  // the offset creates a hidden constant plaintext that single decryption can
  // miss but ct*ct immediately squares into an outlier.
  // BLB_DISABLE_RING2FIELD_OFFSET=1 (debug) skips this so we can isolate
  // the offset's contribution from the rest of the chain.
  bool disable_offset_for_debug = false;
  if (party == sci::ALICE) {
    if (const char* env = std::getenv("BLB_DISABLE_RING2FIELD_OFFSET")) {
      disable_offset_for_debug = (env[0] && env[0] != '0');
    }
  }
  if (party == sci::ALICE && !disable_offset_for_debug) {
    __uint128_t two_to_bit_ext_mod_p;
    if (bit_ext >= 64) {
      // 2^64 mod p: use ((2^64 - 1) mod p + 1) mod p to stay in __uint128_t.
      two_to_bit_ext_mod_p = (((__uint128_t)1 << 64) - 1) % p;
      two_to_bit_ext_mod_p = (two_to_bit_ext_mod_p + 1) % p;
    } else {
      two_to_bit_ext_mod_p = ((__uint128_t)1 << bit_ext) % p;
    }
    // -2^bit_ext mod p = p - (2^bit_ext mod p)
    uint64_t neg_2k = (uint64_t)((p - (uint64_t)two_to_bit_ext_mod_p) % p);
    for (int i = 0; i < num_ops; i++) {
      output.data[i] = (uint64_t)(((__uint128_t)output.data[i] + neg_2k) % p);
    }
  } else if (party == sci::ALICE && disable_offset_for_debug) {
    static bool printed_warning = false;
    if (!printed_warning) {
      std::cout << "[BLB_DISABLE_RING2FIELD_OFFSET=1] ring_to_field: "
                << "ALICE skipping -2^bit_ext offset (DEBUG ONLY: breaks "
                << "wrap correction for negative shares)" << std::endl;
      printed_warning = true;
    }
  }

  // Step 5: scale-up in Z_p when s_in < s_out.  We multiply each share by
  // 2^(s_out - s_in) mod p; this commutes with the additive sharing and
  // leaves the sum at the desired CKKS scale.
  if (s_in < s_out) {
    int scale_shift = s_out - s_in;
    __uint128_t scale_factor;
    if (scale_shift >= 64) {
      scale_factor = (((__uint128_t)1 << 63) % p);
      // generic exponentiation by 2 in case scale_shift > 63 (defensive);
      for (int b = 63; b < scale_shift; ++b) {
        scale_factor = (scale_factor * 2) % p;
      }
    } else {
      scale_factor = ((__uint128_t)1 << scale_shift) % p;
    }
    for (int i = 0; i < num_ops; i++) {
      __uint128_t v = (__uint128_t)output.data[i] * scale_factor;
      output.data[i] = (uint64_t)(v % p);
    }
  }
  output.s = s_out;

  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}

void NonLinear::gt_p_sub(int nthreads, uint64_t* input, uint64_t p, uint64_t* output, int size, int ell, int s_in, int s_out){
    std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                gt_p_sub_thread, 
                i, 
                party, 
                &input[offset], 
                p,
                &output[offset], 
                lnum_ops,
                ell,
                s_in, 
                s_out,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

void NonLinear::gt_p_sub_part1(int nthreads, uint64_t* input, uint64_t p, uint64_t* output, int size, int ell, int s_in, int s_out){
    std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                gt_p_sub_part1_thread, 
                i, 
                party, 
                &input[offset], 
                p,
                &output[offset], 
                lnum_ops,
                ell,
                s_in, 
                s_out,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

void NonLinear::gt_p_sub_part2(int nthreads, uint64_t* input, uint64_t* output, int size, int ell, int s_in, int s_out){
    std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                gt_p_sub_part2_thread, 
                i, 
                party, 
                &input[offset], 
                &output[offset], 
                lnum_ops,
                ell,
                s_in, 
                s_out,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

// mod p to mod 2^bit_out, p是密文模数，bit_out是输出位宽
void NonLinear::field_to_ring(int nthreads, uint64_t* input, uint64_t p, uint64_t* output, int size, int bit_out, int s_in, int s_out){
    std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                field_to_ring_thread, 
                i, 
                party, 
                &input[offset], 
                p,
                &output[offset], 
                lnum_ops,
                bit_out,
                s_in, 
                s_out,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

// p是密文模数，bitwidth是输入位宽
// Given x0 + x1 = x mod 2^k
// Compute h0 + h1 = x mod p with probability > 1 - |x|/2^k
void NonLinear::ring_to_field(int nthreads, uint64_t* input, uint64_t p, uint64_t* output, int size, int bitwidth, int s_in, int s_out){
    std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
          lnum_ops = size - offset;
        } else {
          lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                ring_to_field_thread, 
                i, 
                party, 
                &input[offset], 
                p,
                &output[offset], 
                lnum_ops,
                bitwidth,
                s_in, 
                s_out,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

void mul_thread(int tid, int party, uint64_t *x, uint64_t* z, uint64_t *y, int num_ops, int ell, int s, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  BoolArray all_1 = fpmath->bool_op->input(sci::ALICE, num_ops, uint8_t(1));
  BoolArray all_0 = fpmath->bool_op->input(sci::ALICE, num_ops, uint8_t(0));
  FixArray input_x = fpmath->fix->input(this_party, num_ops, x, true, ell, s);
  FixArray input_y = fpmath->fix->input(this_party, num_ops, z, true, ell, s);
  BoolArray msb_x = fpmath->fix->MSB(input_x);
  BoolArray msb_y = fpmath->fix->MSB(input_y);
  FixArray output = fpmath->fix->mul(input_x, input_y, ell + s, msb_x.data, msb_y.data);
  output = fpmath->fix->truncate_reduce(output, s);
  output = fpmath->fix->extend(output, 64);
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}

void  NonLinear::n_matrix_mul(
  int nthreads, 
  uint64_t* input_1,
  uint64_t* input_2, 
  uint64_t* output, 
  int n, 
  int dim1, 
  int dim2, 
  int dim3, 
  int ell, 
  int s){

  // dim3 x dim2
  uint64_t* input_2_trans = new uint64_t[n*dim2*dim3];
  for(int nm = 0; nm < n; nm++){
    int matrix_offset = nm*dim2*dim3;
    for(int j = 0; j < dim3; j ++){
      for(int i = 0; i < dim2; i++){
        input_2_trans[j*dim2 + i + matrix_offset] = 
          input_2[i*dim3 + j + matrix_offset];
      }
    }
  }

  
  uint64_t* input_1_dup = new uint64_t[n*dim1*dim2*dim3];
  uint64_t* input_2_dup = new uint64_t[n*dim1*dim2*dim3];
  for(int nm = 0; nm < n; nm++){
    int matrix_offset = nm*dim1*dim2*dim3;
    int matrix_offset_2 = nm*dim2*dim3;
    for(int i = 0; i < dim1; i++){
      memcpy(&input_2_dup[i*dim2*dim3 + matrix_offset], &input_2_trans[matrix_offset_2], dim2*dim3*sizeof(uint64_t));
    }
  }

  

  for(int nm = 0; nm < n; nm++){
    int matrix_offset = nm*dim1*dim2*dim3;
    int matrix_offset_2 = nm*dim1*dim2;
    for(int i = 0; i < dim1; i++){
      for(int j = 0; j < dim3; j++){
        memcpy(&input_1_dup[i*dim2*dim3 + j*dim2 + matrix_offset], &input_1[i*dim2 + matrix_offset_2], dim2*sizeof(uint64_t));
      }
    }
  }

  int size = n*dim1*dim2*dim3;
  // int size = 128;
  uint64_t* output_tmp = new uint64_t[n*dim1*dim2*dim3];
  std::thread threads[nthreads];

  int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                mul_thread, 
                i, 
                party, 
                &input_1_dup[offset], 
                &input_2_dup[offset], 
                &output_tmp[offset], 
                lnum_ops,
                ell,
                s,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }

    // print_ss(&input_2_dup[0], 8, ell, s);
    // print_ss(&input_1_dup[0], 8, ell, s);
    // print_ss(&output_tmp[0], 8, ell, s);
    // return;

    for(int nm = 0; nm < n; nm++){
    int matrix_offset = nm*dim1*dim2*dim3;
    int matrix_offset_2 = nm*dim1*dim3;
      for(int i = 0; i < dim1; i++){
        for(int k = 0; k < dim3; k++){
          output[i*dim3 + k + matrix_offset_2] = 0;
          for(int j = 0; j < dim2; j++){
            output[i*dim3 + k + matrix_offset_2] += output_tmp[i*dim3*dim2 + k*dim2 + j + matrix_offset];
          }
        }
      }
    }

    delete[] input_2_trans;
    delete[] input_1_dup;
    delete[] input_2_dup;
    delete[] output_tmp;
}

void matmul_thread(
  int tid, 
  int party, 
  uint64_t *a, 
  uint64_t* b, 
  uint64_t *c, 
  int dim1, 
  int dim2, 
  int dim3, 
  int ell_in_1, 
  int ell_in_2, 
  int ell_out, 
  int s_in_1,
  int s_in_2,
  int s_out, 
  FPMath *fpmath) {
  
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  int extra_scale = s_in_1 + s_in_2 - s_out;
  // auto t_pc = high_resolution_clock::now();
  // cout << "> [TIMING]: mul takes:" << interval_2(t_pc) << " sec" << endl; 
  BoolArray all_0 = fpmath->bool_op->input(sci::ALICE, dim1*dim3, uint8_t(0));
  BoolArray all_1 = fpmath->bool_op->input(sci::ALICE, dim1*dim3, uint8_t(1));
  fpmath->fix->mult->matrix_multiplication(
      dim1,
      dim2,
      dim3,
      a,
      b,
      c,
      ell_in_1,
      ell_in_2,
      ell_out + extra_scale,
      true,
      true,
      true,
      MultMode::None, 
      all_0.data,
      nullptr
    );
    
    FixArray ret = fpmath->fix->input(this_party, dim1*dim3, c, true, ell_out+extra_scale, s_in_1 + s_in_2);
    if(extra_scale > 0){
      ret = fpmath->fix->truncate_reduce(ret, extra_scale);
    }
    // ret = fpmath->fix->extend(ret, 64);
    memcpy(c, ret.data, (dim1*dim3)*sizeof(uint64_t));
}

void  NonLinear::n_matrix_mul_iron(
  int nthreads, 
  uint64_t* input_1,
  uint64_t* input_2, 
  uint64_t* output, 
  int n, 
  int dim1, 
  int dim2, 
  int dim3, 
  int ell_in_1, 
  int ell_in_2, 
  int ell_out, 
  int s_in_1,
  int s_in_2,
  int s_out){

  std::thread threads[n];

  for (int i = 0; i < n; ++i) {
      threads[i] =
          std::thread(
              matmul_thread, 
              i, 
              party, 
              &input_1[i*dim1*dim2],
              &input_2[i*dim2*dim3],
              &output[i*dim1*dim3],
              dim1,
              dim2,
              dim3,
              ell_in_1,
              ell_in_2,
              ell_out,
              s_in_1,
              s_in_2,
              s_out,
              this->fpmath[i]);
  }
  for (int i = 0; i < n; ++i) {
      threads[i].join();
  }
}

void p_matmul_thread(
  int tid, 
  int party, 
  uint64_t *a, 
  uint64_t *b, 
  uint64_t *c, 
  int shard, 
  int dim1, 
  int dim2, 
  int dim3, 
  int ell_in_1, 
  int ell_in_2, 
  int ell_out, 
  int s_in_1,
  int s_in_2,
  int s_out, 
  FPMath *fpmath) {
  
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  int extra_scale = s_in_1 + s_in_2 - s_out;
  int dim3_shard = dim3 / shard;
  uint64_t* b_shard = new uint64_t[dim2*dim3_shard];
  uint64_t* c_shard = new uint64_t[dim1*dim3_shard];

  for(int i = 0; i < dim2; i++){
    int offset = i*dim3 + tid*dim3_shard;
    memcpy(&b_shard[i*dim3_shard], &b[offset], dim3_shard*sizeof(uint64_t));
  }

  BoolArray all_0 = fpmath->bool_op->input(sci::ALICE, dim1*dim3, uint8_t(0));
  BoolArray all_1 = fpmath->bool_op->input(sci::ALICE, dim1*dim3, uint8_t(1));
  fpmath->fix->mult->matrix_multiplication(
      dim1,
      dim2,
      dim3_shard,
      a,
      b_shard,
      c_shard,
      ell_in_1,
      ell_in_2,
      ell_out + extra_scale,
      true,
      true,
      true,
      MultMode::None
    );
    
    FixArray ret = fpmath->fix->input(this_party, dim1*dim3_shard, c_shard, true, ell_out+extra_scale, s_in_1 + s_in_2);
    if(extra_scale > 0){
      ret = fpmath->fix->truncate_reduce(ret, extra_scale);
    }

    for(int i = 0; i < dim1; i++){
      int offset = i*dim3 + tid*dim3_shard;
      memcpy(&c[offset], &c_shard[i*dim3_shard], dim3_shard*sizeof(uint64_t));
    }

    delete[] b_shard;
    delete[] c_shard;
}


void  NonLinear::p_matrix_mul_iron(
  int nthreads, 
  uint64_t* input_1,
  uint64_t* input_2, 
  uint64_t* output, 
  int dim1, 
  int dim2, 
  int dim3, 
  int ell_in_1, 
  int ell_in_2, 
  int ell_out, 
  int s_in_1,
  int s_in_2,
  int s_out){

  assert(dim3 / nthreads != 0);

  std::thread threads[nthreads];

  for (int i = 0; i < nthreads; ++i) {
      threads[i] =
          std::thread(
              p_matmul_thread, 
              i, 
              party, 
              input_1,
              input_2,
              output,
              nthreads,
              dim1,
              dim2,
              dim3,
              ell_in_1,
              ell_in_2,
              ell_out,
              s_in_1,
              s_in_2,
              s_out,
              this->fpmath[i]);
  }
  for (int i = 0; i < nthreads; ++i) {
      threads[i].join();
  }
}

void right_shift_thread(int tid, int party, uint64_t *x, int a, uint64_t *y, int num_ops, int ell, int s, FPMath *fpmath, bool msb=false) {
  int this_party = fpmath->party;
  FixArray input = fpmath->fix->input(this_party, num_ops, x, true, ell, s);
  FixArray output;
  if(msb){
    uint8_t* msb_x = new uint8_t[num_ops];
    output = fpmath->fix->right_shift(input, a, msb_x);
  }
  else{
    output = fpmath->fix->right_shift(input, a, nullptr);
  }
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}

void NonLinear::right_shift(int nthreads, uint64_t* input, int a, uint64_t* output, int size, int ell, int s, bool msb){
    std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                right_shift_thread, 
                i, 
                party, 
                &input[offset], 
                a,
                &output[offset], 
                lnum_ops,
                ell,
                s,
                this->fpmath[i], msb);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

void reduce_thread(int tid, int party, uint64_t *x, uint64_t *y, int num_ops, int ell_in, int ell_out, int s, FPMath *fpmath) {
  int this_party = fpmath->party;
  FixArray input = fpmath->fix->input(this_party, num_ops, x, true, ell_in, s);
  FixArray output = fpmath->fix->reduce(input, ell_out);
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}


void NonLinear::reduce(int nthreads, uint64_t* input, uint64_t* output, int size, int ell_in, int ell_out, int s){
  std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                reduce_thread, 
                i, 
                party, 
                &input[offset], 
                &output[offset], 
                lnum_ops,
                ell_in,
                ell_out,
                s,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

// BLB §C.4: SiRNN signed-extension Π_Ext^{2^ell_in, 2^ell_out} thread.  Marks
// the input as SIGNED so FixOp::extend dispatches to XTProtocol::s_extend.
// We pass msb_x=nullptr so XTProtocol::s_extend (→ z_extend) uses the
// MillionaireProtocol-based wrap_computation -- the underlying value's MSB
// is unknown a priori (negative slot values have MSB=1) so we cannot
// safely supply a zero msb_x.
void extend_thread(int tid, int party, uint64_t *x, uint64_t *y, int num_ops,
                   int ell_in, int ell_out, int s, FPMath *fpmath) {
  int this_party = fpmath->party;
  FixArray input = fpmath->fix->input(this_party, num_ops, x, true, ell_in, s);
  FixArray output = fpmath->fix->extend(input, ell_out, /*msb_x=*/nullptr);
  memcpy(y, output.data, num_ops * sizeof(uint64_t));
}

void NonLinear::extend(int nthreads, uint64_t* input, uint64_t* output, int size, int ell_in, int ell_out, int s){
  if (ell_in == ell_out) {
    memcpy(output, input, size * sizeof(uint64_t));
    return;
  }
  std::thread threads[nthreads];
  int chunk_size = size / nthreads;
  for (int i = 0; i < nthreads; ++i) {
    int offset = i * chunk_size;
    int lnum_ops;
    if (i == (nthreads - 1)) {
      lnum_ops = size - offset;
    } else {
      lnum_ops = chunk_size;
    }
    threads[i] = std::thread(
        extend_thread, i, party, &input[offset], &output[offset],
        lnum_ops, ell_in, ell_out, s, this->fpmath[i]);
  }
  for (int i = 0; i < nthreads; ++i) {
    threads[i].join();
  }
}

void NonLinear::print_ss(uint64_t* input, int length, int ell, int s){
  FixArray tmp = fpmath[0]->fix->input(party, length, input, true, ell, s);
  fpmath[0]->print(tmp);
}

FixArray NonLinear::to_public(uint64_t* input, int length, int ell, int s){
  FixArray tmp = fpmath[0]->fix->input(party, length, input, true, ell, s);
  tmp = fpmath[0]->fix->extend(tmp, 64);
  tmp = fpmath[0]->fix->output(sci::PUBLIC, tmp);
  return tmp;
}

void cancel_wrap_thread(int tid, int party, uint64_t *x, uint64_t *y, int num_ops, int ell, int s, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  BoolArray all_0 = fpmath->bool_op->input(sci::ALICE, num_ops, uint8_t(0));
  FixArray input = fpmath->fix->input(this_party, num_ops, x, true, ell, s);
  // FixArray input_2 = fpmath->fix->input(this_party, num_ops, x, true, ell, s);
  // for(int i =0; i < num_ops; i++){
  //   input_2.data[i] -= 1 << (ell - 1);
  //   input_2.data[i] &= input_2.ell_mask();
  // }
  // BoolArray wrap, zero_test;
  // tie(wrap, zero_test) = fpmath->fix->wrap_and_zero_test(input);
  FixArray output = fpmath->fix->extend(input, 37);
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}


void NonLinear::cancel_wrap(int nthreads, uint64_t* input, uint64_t* output, int size, int ell, int s){
  std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                cancel_wrap_thread, 
                i, 
                party, 
                &input[offset], 
                &output[offset], 
                lnum_ops,
                ell,
                s,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}

void NonLinear::pruning(
  uint64_t* l, 
  int packing_num,
  int l_dim,
  int l_array_size, 
  int l_ell, 
  int l_s, 
  uint64_t* softmax_v,
  int sv_ell, 
  int sv_s, 
  uint64_t* h1,
  int h1_ell, 
  int h1_s, 
  int input_dim,
  int common_dim,
  uint64_t* softmax_v_pruned,
  uint64_t* h1_pruned){

  assert(l_dim == input_dim);

  FPMath *fpmath_ = this->fpmath[0];


  FixArray sum_l = fpmath_->fix->input(party, l_dim, (uint64_t)0 ,false, l_ell, l_s);
  FixArray softmax_v_fix = fpmath_->fix->input(party, input_dim*common_dim, softmax_v, true, sv_ell, sv_s);
  FixArray h1_fix= fpmath_->fix->input(party, input_dim*common_dim, h1, true, h1_ell, h1_s);

  for(int i = 0; i < packing_num; i++){
    vector<FixArray> l_fix;
    for(int j = 0; j < l_dim; j++){
      int offset = i*l_dim*l_array_size + j*l_array_size;
      l_fix.push_back(fpmath_->fix->input(party, l_array_size, &l[offset], false, l_ell, l_s));
    }
    sum_l = fpmath_->fix->add(sum_l, fpmath_->fix->tree_sum(l_fix));
  }

  // print_ss(sum_l.data, 128, 25, 0);

  FixArray sorted_sum_l;

  // FixArray sorted_tmp;
  // FixArray tmp(party, 128, false, 16, 0);
  // for(int i =0; i < 128; i++){
  //   tmp.data[i] = 128 - i;
  // }

  // tie(sorted_tmp, std::ignore, std::ignore) = 
  //   fpmath_->bitonic_sort_and_swap(tmp, FixArray(), FixArray(), false);

  // print_ss(tmp.data, 8, 16, 0);
  // print_ss(sorted_tmp.data, 8, 16, 0);
  // return;

  // A HACK: fix later

  sum_l = fpmath_->fix->extend(sum_l, l_ell + 1);
  sum_l.signed_ = true;

  tie(sorted_sum_l, std::ignore, std::ignore) = 
    fpmath_->bitonic_sort_and_swap(sum_l, FixArray(), FixArray(), false);

  int median_pos = (l_array_size/2) - 1;

  FixArray median = fpmath_->fix->input(
    party, 
    sorted_sum_l.size, 
    sorted_sum_l.data[median_pos],
    sorted_sum_l.signed_, 
    sorted_sum_l.ell, 
    sorted_sum_l.s
  );

  FixArray all_0 = fpmath_->fix->input(
    party, 
    sorted_sum_l.size, 
    (uint64_t)0,
    sorted_sum_l.signed_, 
    sorted_sum_l.ell, 
    sorted_sum_l.s
  );

  FixArray all_128 = fpmath_->fix->input(
    party, 
    sorted_sum_l.size, 
    (uint64_t)64,
    sorted_sum_l.signed_, 
    sorted_sum_l.ell, 
    sorted_sum_l.s
  );

  FixArray indices = fpmath_->fix->input(
    party, 
    sorted_sum_l.size, 
    (uint64_t)0,
    sorted_sum_l.signed_, 
    sorted_sum_l.ell, 
    sorted_sum_l.s
  );

  if (party == sci::ALICE){
    for(int i = 0; i < sorted_sum_l.size; i++){
      indices.data[i] = i;
    }
  }

  BoolArray cmp = fpmath_->fix->GT(sum_l, median);
  FixArray indice_plus_scores = fpmath_->fix->if_else(cmp, all_128, all_0);
  indice_plus_scores = fpmath_->fix->add(indice_plus_scores, indices);

  FixArray res_softmax_v;
  FixArray res_h1;

  tie(std::ignore, res_softmax_v, res_h1) = 
    fpmath_->bitonic_sort_and_swap(indice_plus_scores, softmax_v_fix, h1_fix, true);

  memcpy(softmax_v_pruned, res_softmax_v.data, res_softmax_v.size*sizeof(uint64_t) / 2);
  memcpy(h1_pruned, res_h1.data, res_h1.size*sizeof(uint64_t) / 2);
}

void convert_l_to_p_thread(int tid, int party, uint64_t *x, uint64_t *y, int num_ops, int ell, int s, int l, uint64_t p, FPMath *fpmath) {
  int this_party;
  if (tid & 1) {
    this_party = 3 - party;
  } else {
    this_party = party;
  }
  FixArray input = fpmath->fix->input(this_party, num_ops, x, true, ell, s);
  BoolArray wrap = fpmath->fix->wrap(input);
  FixArray output = fpmath->fix->if_else(wrap, input, input);
  memcpy(y, output.data, num_ops*sizeof(uint64_t));
}

void NonLinear::convert_l_to_p(int nthreads, uint64_t* input, uint64_t* output, int l, uint64_t p, int size, int ell, int s){
  std::thread threads[nthreads];
    int chunk_size = size / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
        lnum_ops = size - offset;
        } else {
        lnum_ops = chunk_size;
        }
        threads[i] =
            std::thread(
                convert_l_to_p_thread, 
                i, 
                party, 
                &input[offset], 
                &output[offset], 
                lnum_ops,
                ell,
                s,
                l,
                p,
                this->fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
}
