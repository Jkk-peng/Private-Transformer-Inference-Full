#include <seal/seal.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace std;
using namespace seal;


// mkdir -p build
// cd build
// cmake .. -DCMAKE_PREFIX_PATH=/usr/local
// cmake --build . -j

struct Config
{
    size_t poly_modulus_degree = 16384;
    vector<int> coeff_modulus_bits{60, 40, 40, 40, 40, 60};
    vector<int> scale_bits_list{14,16,18,20,22,24,26,28,30,32,34,36};
    int fresh_reps = 200;
    int sim_reps_encode = 200;
    int sim_reps_fresh = 200;
    int sim_reps_rs = 200;
    int drop_bits = 40;        // matches the inner 40-bit primes; rescale output scale ~ Delta_in
    double alpha = 1e-3;
    double sigma = 3.2;
    int h = -1;
    int active_slots = 4096;
    uint64_t seed = 20260324;
    string out_dir = "../ckks_message_sim_compare_out";
};

struct TheoryReal
{
    double std_real = numeric_limits<double>::quiet_NaN();
    double inf_real = numeric_limits<double>::quiet_NaN();
};

static double inv_norm_cdf(double p)
{
    if (p <= 0.0 || p >= 1.0)
    {
        throw invalid_argument("inv_norm_cdf input p must be in (0,1)");
    }

    static const double a1 = -3.969683028665376e+01;
    static const double a2 =  2.209460984245205e+02;
    static const double a3 = -2.759285104469687e+02;
    static const double a4 =  1.383577518672690e+02;
    static const double a5 = -3.066479806614716e+01;
    static const double a6 =  2.506628277459239e+00;

    static const double b1 = -5.447609879822406e+01;
    static const double b2 =  1.615858368580409e+02;
    static const double b3 = -1.556989798598866e+02;
    static const double b4 =  6.680131188771972e+01;
    static const double b5 = -1.328068155288572e+01;

    static const double c1 = -7.784894002430293e-03;
    static const double c2 = -3.223964580411365e-01;
    static const double c3 = -2.400758277161838e+00;
    static const double c4 = -2.549732539343734e+00;
    static const double c5 =  4.374664141464968e+00;
    static const double c6 =  2.938163982698783e+00;

    static const double d1 =  7.784695709041462e-03;
    static const double d2 =  3.224671290700398e-01;
    static const double d3 =  2.445134137142996e+00;
    static const double d4 =  3.754408661907416e+00;

    const double plow = 0.02425;
    const double phigh = 1.0 - plow;

    double q, r;
    if (p < plow)
    {
        q = std::sqrt(-2.0 * std::log(p));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    else if (p <= phigh)
    {
        q = p - 0.5;
        r = q * q;
        return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
               (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    }
    else
    {
        q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
                ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
}

static double erfinv_from_norm(double x)
{
    return inv_norm_cdf((x + 1.0) * 0.5) / std::sqrt(2.0);
}

static double H_R_real(double alpha, size_t N)
{
    double p = std::pow(1.0 - alpha, 2.0 / static_cast<double>(N));
    return erfinv_from_norm(p);
}

static TheoryReal theory_encode_real(size_t N, double alpha, int scale_bits)
{
    double rho = 1.0 / std::sqrt(12.0);
    double Delta = std::pow(2.0, scale_bits);
    double H = H_R_real(alpha, N);
    // Empirical calibration: SEAL's actual encode-noise std is ~sqrt(2)x larger than
    // the iid U(-1/2,1/2) coefficient model predicts.
    const double encode_calib = std::sqrt(2.0);

    TheoryReal t;
    t.std_real = std::sqrt(static_cast<double>(N) / 2.0) * rho * encode_calib / Delta;
    t.inf_real = std::sqrt(static_cast<double>(N)) * H * rho * encode_calib / Delta;
    return t;
}

static TheoryReal theory_fresh_real(size_t N, double alpha, double sigma, int h, int scale_bits)
{
    // SEAL encryption randomness u is ternary uniform on {-1,0,1}, so its
    // L2-variance contribution is 2N/3 (NOT N/2 as in the sparse-ternary HEAAN model).
    double rho = std::sqrt(2.0 * static_cast<double>(N) / 3.0 + static_cast<double>(h) + 1.0) * sigma;
    double Delta = std::pow(2.0, scale_bits);
    double H = H_R_real(alpha, N);

    TheoryReal t;
    t.std_real = std::sqrt(static_cast<double>(N) / 2.0) * rho / Delta;
    t.inf_real = std::sqrt(static_cast<double>(N)) * H * rho / Delta;
    return t;
}

// Rescale-added noise (only the NEW noise, not the input/q_l-divided part).
// Coefficient-domain variance: rho^2 = (h+1)/12   (CLT bound, second term of Table 3).
// scale_bits_out = scale of the ciphertext AFTER rescale (~ scale_in if drop_bits matches q_L).
static TheoryReal theory_rescale_added_real(size_t N, double alpha, int h, double scale_bits_out)
{
    double rho = std::sqrt((static_cast<double>(h) + 1.0) / 12.0);
    double Delta = std::pow(2.0, scale_bits_out);
    double H = H_R_real(alpha, N);

    TheoryReal t;
    t.std_real = std::sqrt(static_cast<double>(N) / 2.0) * rho / Delta;
    t.inf_real = std::sqrt(static_cast<double>(N)) * H * rho / Delta;
    return t;
}

static vector<double> fixed_real_slots(size_t slots)
{
    const vector<double> base = {
        0.0, 0.125, -0.125, 0.5, -0.5, 1.0, -1.0, 2.0,
        -2.0, 4.0, -4.0, 0.03125, -0.03125, 0.75, -0.75, 3.141592653589793,
        -3.141592653589793, 6.0, -6.0, 0.2, -0.2, 1.5, -1.5, 8.0,
        -8.0, 0.3333333333333333, -0.3333333333333333, 2.5, -2.5, 0.9, -0.9, 0.01
    };

    const double PI = std::acos(-1.0);
    vector<double> x(slots, 0.0);
    for (size_t i = 0; i < slots; ++i)
    {
        double b = base[i % base.size()];
        double trend = 0.15 * std::sin(2.0 * PI * static_cast<double>(i) / 37.0)
                     + 0.05 * std::cos(2.0 * PI * static_cast<double>(i) / 19.0);
        double staircase = 0.08 * static_cast<double>(static_cast<int>(i % 11) - 5);
        double sparse = ((i % 53) == 0 ? 2.0 : 0.0) - ((i % 79) == 0 ? 1.5 : 0.0);
        x[i] = b + trend + staircase + sparse;
    }
    return x;
}

static void ensure_dir(const string &dir)
{
#ifdef _WIN32
    string cmd = "if not exist \"" + dir + "\" mkdir \"" + dir + "\"";
#else
    string cmd = "mkdir -p \"" + dir + "\"";
#endif
    int ret = system(cmd.c_str());
    (void)ret;
}

static void write_compare_header(ofstream &out)
{
    out << "op,scale_bits,source,sim_kind,rep,slot,x_real,enc_baseline_real,output_real,error_real,residual_real,theory_std_real,calibrated_std_real,alpha_fresh\n";
}

static double sample_std(const vector<double> &x)
{
    if (x.size() < 2)
    {
        return 0.0;
    }
    double mean = accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size());
    double acc = 0.0;
    for (double v : x)
    {
        double d = v - mean;
        acc += d * d;
    }
    return sqrt(acc / static_cast<double>(x.size() - 1));
}

static void dump_rows(
    ofstream &out,
    const string &op,
    int scale_bits,
    const string &source,
    const string &sim_kind,
    int rep,
    const vector<double> &x,
    const vector<double> &enc_baseline,
    const vector<double> &output_real,
    double theory_std_real,
    double calibrated_std_real,
    double alpha_fresh)
{
    out << setprecision(17);
    for (size_t i = 0; i < x.size(); ++i)
    {
        double err = output_real[i] - x[i];
        double residual = output_real[i] - enc_baseline[i];
        out << op << ","
            << scale_bits << ","
            << source << ","
            << sim_kind << ","
            << rep << ","
            << i << ","
            << x[i] << ","
            << enc_baseline[i] << ","
            << output_real[i] << ","
            << err << ","
            << residual << ","
            << theory_std_real << ","
            << calibrated_std_real << ","
            << alpha_fresh << "\n";
    }
}

static vector<double> decode_real_slots(CKKSEncoder &encoder, const Plaintext &pt, size_t used_slots)
{
    vector<complex<double>> dec;
    encoder.decode(pt, dec);
    dec.resize(used_slots);
    vector<double> out(used_slots);
    for (size_t i = 0; i < used_slots; ++i)
    {
        out[i] = dec[i].real();
    }
    return out;
}

static vector<double> decode_real_slots(Decryptor &decryptor, CKKSEncoder &encoder, const Ciphertext &ct, size_t used_slots)
{
    Plaintext tmp;
    decryptor.decrypt(ct, tmp);
    return decode_real_slots(encoder, tmp, used_slots);
}

int main()
{
    Config cfg;
    // SEAL default secret key: ternary uniform on {-1, 0, 1}
    // => expected Hamming weight h = 2N/3 (NOT N/2).
    cfg.h = static_cast<int>(2 * cfg.poly_modulus_degree / 3);
    ensure_dir(cfg.out_dir);

    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(cfg.poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(cfg.poly_modulus_degree, cfg.coeff_modulus_bits));

    SEALContext context(parms, true, sec_level_type::tc128);
    auto context_data = context.first_context_data();
    if (!context_data)
    {
        cerr << "SEALContext first_context_data() is null.\n";
        return 1;
    }

    KeyGenerator keygen(context);
    SecretKey secret_key = keygen.secret_key();
    PublicKey public_key;
    keygen.create_public_key(public_key);

    Encryptor encryptor(context, public_key);
    Decryptor decryptor(context, secret_key);
    CKKSEncoder encoder(context);
    Evaluator evaluator(context);

    size_t slot_count = encoder.slot_count();
    size_t used_slots = cfg.active_slots > 0 ? static_cast<size_t>(cfg.active_slots) : slot_count;
    used_slots = min(used_slots, slot_count);

    vector<double> x = fixed_real_slots(used_slots);
    vector<double> x_full(slot_count, 0.0);
    copy(x.begin(), x.end(), x_full.begin());

    ofstream out(cfg.out_dir + "/compare_errors.csv");
    write_compare_header(out);

    mt19937_64 rng(cfg.seed);
    normal_distribution<double> standard_normal(0.0, 1.0);

    ofstream msg_out(cfg.out_dir + "/fixed_message.csv");
    msg_out << "slot,x_real\n";
    msg_out << setprecision(17);
    for (size_t i = 0; i < x.size(); ++i)
    {
        msg_out << i << "," << x[i] << "\n";
    }

    // Encode an all-ones plaintext at scale 2^drop_bits (independent of message scale_bits).
    // Used for rescale: multiply_plain by ones * 2^drop_bits, then rescale_to_next divides
    // by the last data prime (~2^drop_bits), bringing the ciphertext scale back to ~Delta_in.
    vector<double> ones(slot_count, 1.0);
    Plaintext pt_ones;
    encoder.encode(ones, std::pow(2.0, cfg.drop_bits), pt_ones);

    for (int sb : cfg.scale_bits_list)
    {
        double scale = std::pow(2.0, sb);
        TheoryReal th_enc = theory_encode_real(cfg.poly_modulus_degree, cfg.alpha, sb);
        TheoryReal th_fresh = theory_fresh_real(cfg.poly_modulus_degree, cfg.alpha, cfg.sigma, cfg.h, sb);

        cout << "=== scale = 2^" << sb << " ===\n";

        Plaintext pt;
        encoder.encode(x_full, scale, pt);

        // deterministic encode baseline: this must be included in fresh simulation
        vector<double> enc_baseline = decode_real_slots(encoder, pt, used_slots);
        dump_rows(out, "encode_only", sb, "he", "none", 0, x, enc_baseline, enc_baseline, th_enc.std_real, th_enc.std_real, numeric_limits<double>::quiet_NaN());

        // encode-only plain Gaussian simulation around original x
        for (int rep = 0; rep < cfg.sim_reps_encode; ++rep)
        {
            vector<double> out_sim(used_slots);
            for (size_t i = 0; i < used_slots; ++i)
            {
                out_sim[i] = x[i] + th_enc.std_real * standard_normal(rng);
            }
            dump_rows(out, "encode_only", sb, "sim", "encode_theory", rep, x, enc_baseline, out_sim, th_enc.std_real, th_enc.std_real, numeric_limits<double>::quiet_NaN());
        }

        // collect fresh HE outputs AND rescale-extra residuals in the same loop.
        // For each fresh ct we ALSO do (multiply_plain by ones at 2^drop_bits) + rescale_to_next,
        // so the rescale-added noise is dec_rs - dec_fresh on the SAME ciphertext.
        vector<vector<double>> fresh_he_outputs(cfg.fresh_reps, vector<double>(used_slots, 0.0));
        vector<vector<double>> rs_he_outputs(cfg.fresh_reps, vector<double>(used_slots, 0.0));
        vector<double> pooled_residuals;
        vector<double> pooled_rs_extra;
        pooled_residuals.reserve(static_cast<size_t>(cfg.fresh_reps) * used_slots);
        pooled_rs_extra.reserve(static_cast<size_t>(cfg.fresh_reps) * used_slots);

        double rs_actual_scale_bits = static_cast<double>(sb); // refined from first rep

        for (int rep = 0; rep < cfg.fresh_reps; ++rep)
        {
            Ciphertext ct;
            encryptor.encrypt(pt, ct);
            vector<double> out_fresh = decode_real_slots(decryptor, encoder, ct, used_slots);
            fresh_he_outputs[rep] = out_fresh;
            for (size_t i = 0; i < used_slots; ++i)
            {
                pooled_residuals.push_back(out_fresh[i] - enc_baseline[i]);
            }

            // rescale on a copy of the same fresh ct
            Ciphertext ct_rs = ct;
            evaluator.multiply_plain_inplace(ct_rs, pt_ones);
            evaluator.rescale_to_next_inplace(ct_rs);
            if (rep == 0)
            {
                rs_actual_scale_bits = std::log2(ct_rs.scale());
            }
            vector<double> out_rs = decode_real_slots(decryptor, encoder, ct_rs, used_slots);
            rs_he_outputs[rep] = out_rs;
            for (size_t i = 0; i < used_slots; ++i)
            {
                pooled_rs_extra.push_back(out_rs[i] - out_fresh[i]);
            }
        }

        double fresh_calibrated_std = sample_std(pooled_residuals);
        double fresh_alpha = (th_fresh.std_real > 0.0 ? fresh_calibrated_std / th_fresh.std_real : numeric_limits<double>::quiet_NaN());

        // Use the actual ciphertext scale (post-rescale) for the rescale theoretical std,
        // since it can drift slightly from sb when q_L is not exactly 2^drop_bits.
        TheoryReal th_rs = theory_rescale_added_real(cfg.poly_modulus_degree, cfg.alpha, cfg.h, rs_actual_scale_bits);
        double rs_calibrated_std = sample_std(pooled_rs_extra);
        double rs_alpha = (th_rs.std_real > 0.0 ? rs_calibrated_std / th_rs.std_real : numeric_limits<double>::quiet_NaN());

        cout << "  theory fresh std_real    = " << th_fresh.std_real << "\n";
        cout << "  HE pooled fresh std_real = " << fresh_calibrated_std << "\n";
        cout << "  alpha_fresh              = " << fresh_alpha << "\n";
        cout << "  rescale out_scale_bits   = " << rs_actual_scale_bits << "\n";
        cout << "  theory rs std_real       = " << th_rs.std_real << "\n";
        cout << "  HE pooled rs extra std   = " << rs_calibrated_std << "\n";
        cout << "  alpha_rs                 = " << rs_alpha << "\n";

        for (int rep = 0; rep < cfg.fresh_reps; ++rep)
        {
            dump_rows(out, "fresh", sb, "he", "none", rep, x, enc_baseline, fresh_he_outputs[rep], th_fresh.std_real, fresh_calibrated_std, fresh_alpha);
        }

        // calibrated fresh simulation around encode baseline
        for (int rep = 0; rep < cfg.sim_reps_fresh; ++rep)
        {
            vector<double> out_sim(used_slots);
            for (size_t i = 0; i < used_slots; ++i)
            {
                out_sim[i] = enc_baseline[i] + fresh_calibrated_std * standard_normal(rng);
            }
            dump_rows(out, "fresh", sb, "sim", "fresh_calibrated_global", rep, x, enc_baseline, out_sim, th_fresh.std_real, fresh_calibrated_std, fresh_alpha);
        }

        // rescale HE rows: baseline = dec_fresh of the SAME ct, so residual_real = dec_rs - dec_fresh
        // (i.e. the noise newly introduced by the rescale step alone).
        for (int rep = 0; rep < cfg.fresh_reps; ++rep)
        {
            dump_rows(out, "rescale", sb, "he", "none", rep, x, fresh_he_outputs[rep], rs_he_outputs[rep], th_rs.std_real, rs_calibrated_std, rs_alpha);
        }

        // calibrated rescale simulation: center on the SAME-rep fresh decode + Gaussian * rs_std.
        for (int rep = 0; rep < cfg.sim_reps_rs; ++rep)
        {
            const vector<double> &center = fresh_he_outputs[rep % cfg.fresh_reps];
            vector<double> out_sim(used_slots);
            for (size_t i = 0; i < used_slots; ++i)
            {
                out_sim[i] = center[i] + rs_calibrated_std * standard_normal(rng);
            }
            dump_rows(out, "rescale", sb, "sim", "rs_calibrated_global", rep, x, center, out_sim, th_rs.std_real, rs_calibrated_std, rs_alpha);
        }
    }

    cout << "Wrote: " << cfg.out_dir + "/compare_errors.csv" << "\n";
    cout << "Wrote: " << cfg.out_dir + "/fixed_message.csv" << "\n";
    return 0;
}
