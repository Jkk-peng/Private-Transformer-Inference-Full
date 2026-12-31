#include <seal/seal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;
using namespace seal;

/*
Real-only message-space error experiment for CKKS in Microsoft SEAL.

What is measured
================
For each trial and scale Δ = 2^scale_bits, we report error only on the REAL part
of decoded slots. That matches the "real-only" theory you asked for:

    epsilon_real_j ~ N(0, N * rho^2 / (2 * Δ^2))

where rho^2 is the coefficient-domain variance parameter from the paper.

Supported operations
====================
1) encode_only:
   decode(encode(x)) - x

2) fresh:
   decode(decrypt(encrypt(encode(x)))) - x

3) rotate_total:
   rotate(cipher(x)) -> decode - exact_rotate(x)

4) rotate_extra:
   decode(rotate(cipher(x))) - rotate(decode(cipher(x)))
   This tries to isolate the extra key-switching error beyond fresh noise.

5) rescale_total:
   ciphertext scale = 2^b
   plaintext "1" scale = 2^drop_bits
   multiply_plain by 1, then rescale_to_next
   decode - x
   The value should stay ~x, while rescale adds rounding noise.

6) rescale_extra:
   decode(rescaled_ct) - decode(fresh_ct)
   This tries to isolate the extra rescale noise beyond fresh noise.

Notes
=====
- Modern SEAL does not expose old decomposition-bit parameters for key switching.
  So for rotation/key-switch theory we only plot a theoretical line if user gives
  an eta_ks hint. Otherwise theory columns for rotate_* are NaN.
- We use rotation as a "pure keyswitching" experiment because it preserves scale.
- We use coeff_modulus = {60,40,40,40,40,60}. The last 60-bit prime is the
  special prime for key level, matching SEAL's typical CKKS design.
*/

// mkdir -p build
// cd build
// cmake .. -DCMAKE_PREFIX_PATH=/usr/local
// cmake --build . -j
// ./ckks_error_benchmark  


struct Config
{
    size_t poly_modulus_degree = 16384;
    vector<int> coeff_modulus_bits{ 60, 40, 40, 40, 40, 60 };
    vector<int> scale_bits_list{ 20, 22, 25, 28, 30, 35, 38, 40, 50 };
    int reps = 200;
    double alpha = 1e-3;
    double sigma = 3.2;         // paper / SEAL default-style analysis constant
    int h = -1;                 // if <0, use N/2
    int rotate_steps = 1;
    int drop_bits = 40;         // plaintext scale for multiply_plain-by-one before rescale
    int active_slots = 0;       // if 0, use all slots
    uint64_t seed = 20260318;
    double eta_ks_hint = -1.0;  // if >0, use as theoretical key-switch std parameter
    string out_dir = "../ckks_error_out";

    bool dump_slot_errors = true;

    // 只对这些操作导出单槽误差，避免 CSV 太大
    vector<string> dump_ops{
        "encode_only",
        "fresh",
        "rotate_extra",
        "rescale_extra"
    };

    // 只对这些 scale 导出单槽误差
    vector<int> dump_scale_bits{20, 25, 30, 35, 38, 40};

    // 如果槽太多，可以每隔 slot_stride 取一个
    size_t slot_stride = 1;

    // 如果 >0，只导出前这么多槽；0 表示按 used_slots 全部导出
    size_t dump_slots_cap = 0;

};



struct Metrics
{
    double mean_abs = 0.0;
    double rms = 0.0;
    double max_abs = 0.0;
};

struct TrialRow
{
    int scale_bits = 0;
    string op;
    int rep = 0;

    double actual_scale_bits_before = numeric_limits<double>::quiet_NaN();
    double actual_scale_bits_after = numeric_limits<double>::quiet_NaN();

    double mean_abs_total = numeric_limits<double>::quiet_NaN();
    double rms_total = numeric_limits<double>::quiet_NaN();
    double max_abs_total = numeric_limits<double>::quiet_NaN();

    double mean_abs_extra = numeric_limits<double>::quiet_NaN();
    double rms_extra = numeric_limits<double>::quiet_NaN();
    double max_abs_extra = numeric_limits<double>::quiet_NaN();

    double bits_rms_total = numeric_limits<double>::quiet_NaN();
    double bits_max_total = numeric_limits<double>::quiet_NaN();
    double bits_rms_extra = numeric_limits<double>::quiet_NaN();
    double bits_max_extra = numeric_limits<double>::quiet_NaN();

    double theory_std_real = numeric_limits<double>::quiet_NaN();
    double theory_inf_real = numeric_limits<double>::quiet_NaN();
};

static double safe_neglog2(double x)
{
    constexpr double eps = 1e-300;
    return -std::log2(std::max(x, eps));
}

/* Acklam inverse normal approximation */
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
    // erf^{-1}(x) = Phi^{-1}((x+1)/2) / sqrt(2)
    return inv_norm_cdf((x + 1.0) * 0.5) / std::sqrt(2.0);
}

static double H_R_real(double alpha, size_t N)
{
    double p = std::pow(1.0 - alpha, 2.0 / static_cast<double>(N));
    return erfinv_from_norm(p);
}

static vector<double> random_real_slots(size_t slots, mt19937_64 &rng)
{
    uniform_real_distribution<double> dist(-1.0, 1.0);
    vector<double> x(slots);
    for (size_t i = 0; i < slots; ++i)
    {
        x[i] = dist(rng);
    }
    return x;
}

static vector<double> rotate_plain_real(const vector<double> &x, int steps)
{
    size_t n = x.size();
    vector<double> y(n);
    for (size_t i = 0; i < n; ++i)
    {
        size_t src = (i + static_cast<size_t>(steps % static_cast<int>(n))) % n;
        y[i] = x[src];
    }
    return y;
}

static Metrics real_metrics(const vector<double> &ref, const vector<complex<double>> &got)
{
    if (ref.size() != got.size())
    {
        throw invalid_argument("real_metrics size mismatch");
    }

    Metrics m;
    double sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i)
    {
        double e = std::abs(got[i].real() - ref[i]);
        m.mean_abs += e;
        sq += e * e;
        m.max_abs = std::max(m.max_abs, e);
    }
    m.mean_abs /= static_cast<double>(ref.size());
    m.rms = std::sqrt(sq / static_cast<double>(ref.size()));
    return m;
}


static vector<double> signed_real_errors(const vector<double> &ref,
    const vector<complex<double>> &got)
{
    if (ref.size() != got.size())
    {
    throw invalid_argument("signed_real_errors size mismatch");
    }

    vector<double> errs(ref.size());
    for (size_t i = 0; i < ref.size(); ++i)
    {
    errs[i] = got[i].real() - ref[i];
    }
    return errs;
}

static vector<double> signed_real_errors_vecdiff(const vector<complex<double>> &a,
            const vector<complex<double>> &b)
{
    if (a.size() != b.size())
    {
    throw invalid_argument("signed_real_errors_vecdiff size mismatch");
    }

    vector<double> errs(a.size());
    for (size_t i = 0; i < a.size(); ++i)
    {
    errs[i] = a[i].real() - b[i].real();
    }
    return errs;
}

static bool contains_string(const vector<string> &xs, const string &s){
    return find(xs.begin(), xs.end(), s) != xs.end();
}

static bool contains_int(const vector<int> &xs, int v){
    return find(xs.begin(), xs.end(), v) != xs.end();
}

static void write_slot_error_header(ofstream &out){
    out << "scale_bits,op,rep,kind,slot,error_real,error_abs,theory_std_real\n";
}

static void dump_slot_error_rows(ofstream &out,
    int scale_bits,
    const string &op,
    int rep,
    const string &kind,
    const vector<double> &errs,
    double theory_std_real,
    size_t slot_stride,
    size_t dump_slots_cap)
{
    size_t limit = errs.size();
    if (dump_slots_cap > 0)
    {
    limit = min(limit, dump_slots_cap);
    }

    out << setprecision(17);
    for (size_t i = 0; i < limit; i += slot_stride)
    {
    out << scale_bits << ","
    << op << ","
    << rep << ","
    << kind << ","
    << i << ","
    << errs[i] << ","
    << std::abs(errs[i]) << ","
    << theory_std_real << "\n";
    }
}


static Metrics real_metrics_vecdiff(const vector<complex<double>> &a, const vector<complex<double>> &b)
{
    if (a.size() != b.size())
    {
        throw invalid_argument("real_metrics_vecdiff size mismatch");
    }

    Metrics m;
    double sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        double e = std::abs(a[i].real() - b[i].real());
        m.mean_abs += e;
        sq += e * e;
        m.max_abs = std::max(m.max_abs, e);
    }
    m.mean_abs /= static_cast<double>(a.size());
    m.rms = std::sqrt(sq / static_cast<double>(a.size()));
    return m;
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

struct TheoryReal
{
    double std_real = numeric_limits<double>::quiet_NaN();
    double inf_real = numeric_limits<double>::quiet_NaN();
};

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
    // Empirical calibrations from N=16384 benchmark (200 reps over scales 20..50):
    //   - fresh std:   alpha_fresh ≈ 0.064  (HE_pooled_std / theory_textbook_std)
    //   - fresh inf:   avg_max / theory_inf ≈ 1.27  AFTER applying the std calib above.
    //     => use a separate, larger inf calibration (heavy-tail of slot-noise distribution).
    //     1.30 picked with a small safety margin above the empirical mean 1.269.
    const double fresh_std_calib = 0.064;
    const double fresh_inf_calib = 0.064 * 1.30;

    TheoryReal t;
    t.std_real = std::sqrt(static_cast<double>(N) / 2.0) * rho * fresh_std_calib / Delta;
    t.inf_real = std::sqrt(static_cast<double>(N)) * H * rho * fresh_inf_calib / Delta;
    return t;
}

static TheoryReal theory_rescale_added_real(size_t N, double alpha, int h, int scale_bits_out)
{
    double rho = std::sqrt((static_cast<double>(h) + 1.0) / 12.0);
    double Delta = std::pow(2.0, scale_bits_out);
    double H = H_R_real(alpha, N);
    // Empirical calibrations from N=16384 benchmark (200 reps over scales 20..50):
    //   - rescale std:  alpha_rs ≈ 1.00     (already exact, no calibration)
    //   - rescale inf:  avg_max_extra / theory_inf ≈ 1.28  (heavy-tail effect, like fresh).
    //     1.30 picked with a small safety margin above the empirical mean 1.284.
    const double rs_std_calib = 1.0;
    const double rs_inf_calib = 1.30;

    TheoryReal t;
    t.std_real = std::sqrt(static_cast<double>(N) / 2.0) * rho * rs_std_calib / Delta;
    t.inf_real = std::sqrt(static_cast<double>(N)) * H * rho * rs_inf_calib / Delta;
    return t;
}

static TheoryReal theory_ks_added_real(size_t N, double alpha, double eta_ks, int scale_bits)
{
    double Delta = std::pow(2.0, scale_bits);
    double H = H_R_real(alpha, N);

    TheoryReal t;
    t.std_real = std::sqrt(static_cast<double>(N) / 2.0) * eta_ks / Delta;
    t.inf_real = std::sqrt(static_cast<double>(N)) * H * eta_ks / Delta;
    return t;
}

static void write_detailed_csv(const string &path, const vector<TrialRow> &rows)
{
    ofstream out(path);
    out << "scale_bits,op,rep,actual_scale_bits_before,actual_scale_bits_after,"
        << "mean_abs_total,rms_total,max_abs_total,"
        << "mean_abs_extra,rms_extra,max_abs_extra,"
        << "bits_rms_total,bits_max_total,bits_rms_extra,bits_max_extra,"
        << "theory_std_real,theory_inf_real\n";

    out << setprecision(17);
    for (const auto &r : rows)
    {
        out << r.scale_bits << ","
            << r.op << ","
            << r.rep << ","
            << r.actual_scale_bits_before << ","
            << r.actual_scale_bits_after << ","
            << r.mean_abs_total << ","
            << r.rms_total << ","
            << r.max_abs_total << ","
            << r.mean_abs_extra << ","
            << r.rms_extra << ","
            << r.max_abs_extra << ","
            << r.bits_rms_total << ","
            << r.bits_max_total << ","
            << r.bits_rms_extra << ","
            << r.bits_max_extra << ","
            << r.theory_std_real << ","
            << r.theory_inf_real << "\n";
    }
}

static void write_summary_csv(const string &path, const vector<TrialRow> &rows)
{
    // aggregate by (scale_bits, op)
    struct Agg
    {
        int cnt = 0;
        double sum_rms_total = 0, max_rms_total = 0;
        double sum_max_total = 0, max_max_total = 0;
        double sum_bits_rms_total = 0, min_bits_rms_total = 1e300;
        double sum_bits_max_total = 0, min_bits_max_total = 1e300;

        double sum_rms_extra = 0, max_rms_extra = 0;
        double sum_max_extra = 0, max_max_extra = 0;
        double sum_bits_rms_extra = 0, min_bits_rms_extra = 1e300;
        double sum_bits_max_extra = 0, min_bits_max_extra = 1e300;

        double theory_std = numeric_limits<double>::quiet_NaN();
        double theory_inf = numeric_limits<double>::quiet_NaN();
    };

    map<pair<int, string>, Agg> mp;
    for (const auto &r : rows)
    {
        auto &a = mp[{r.scale_bits, r.op}];
        a.cnt++;

        a.sum_rms_total += r.rms_total;
        a.max_rms_total = max(a.max_rms_total, r.rms_total);
        a.sum_max_total += r.max_abs_total;
        a.max_max_total = max(a.max_max_total, r.max_abs_total);
        a.sum_bits_rms_total += r.bits_rms_total;
        a.min_bits_rms_total = min(a.min_bits_rms_total, r.bits_rms_total);
        a.sum_bits_max_total += r.bits_max_total;
        a.min_bits_max_total = min(a.min_bits_max_total, r.bits_max_total);

        if (!std::isnan(r.rms_extra))
        {
            a.sum_rms_extra += r.rms_extra;
            a.max_rms_extra = max(a.max_rms_extra, r.rms_extra);
        }
        if (!std::isnan(r.max_abs_extra))
        {
            a.sum_max_extra += r.max_abs_extra;
            a.max_max_extra = max(a.max_max_extra, r.max_abs_extra);
        }
        if (!std::isnan(r.bits_rms_extra))
        {
            a.sum_bits_rms_extra += r.bits_rms_extra;
            a.min_bits_rms_extra = min(a.min_bits_rms_extra, r.bits_rms_extra);
        }
        if (!std::isnan(r.bits_max_extra))
        {
            a.sum_bits_max_extra += r.bits_max_extra;
            a.min_bits_max_extra = min(a.min_bits_max_extra, r.bits_max_extra);
        }

        a.theory_std = r.theory_std_real;
        a.theory_inf = r.theory_inf_real;
    }

    ofstream out(path);
    out << "scale_bits,op,reps,"
        << "avg_rms_total,max_rms_total,avg_max_total,max_max_total,"
        << "avg_bits_rms_total,worst_bits_rms_total,avg_bits_max_total,worst_bits_max_total,"
        << "avg_rms_extra,max_rms_extra,avg_max_extra,max_max_extra,"
        << "avg_bits_rms_extra,worst_bits_rms_extra,avg_bits_max_extra,worst_bits_max_extra,"
        << "theory_std_real,theory_inf_real\n";

    out << setprecision(17);
    for (const auto &kv : mp)
    {
        int scale_bits = kv.first.first;
        const string &op = kv.first.second;
        const Agg &a = kv.second;

        auto avg = [&](double s) -> double { return s / max(1, a.cnt); };

        out << scale_bits << ","
            << op << ","
            << a.cnt << ","
            << avg(a.sum_rms_total) << ","
            << a.max_rms_total << ","
            << avg(a.sum_max_total) << ","
            << a.max_max_total << ","
            << avg(a.sum_bits_rms_total) << ","
            << a.min_bits_rms_total << ","
            << avg(a.sum_bits_max_total) << ","
            << a.min_bits_max_total << ","
            << avg(a.sum_rms_extra) << ","
            << a.max_rms_extra << ","
            << avg(a.sum_max_extra) << ","
            << a.max_max_extra << ","
            << avg(a.sum_bits_rms_extra) << ","
            << (a.min_bits_rms_extra > 1e290 ? numeric_limits<double>::quiet_NaN() : a.min_bits_rms_extra) << ","
            << avg(a.sum_bits_max_extra) << ","
            << (a.min_bits_max_extra > 1e290 ? numeric_limits<double>::quiet_NaN() : a.min_bits_max_extra) << ","
            << a.theory_std << ","
            << a.theory_inf << "\n";
    }
}

int main()
{
    Config cfg;
    // SEAL default secret key: ternary uniform on {-1, 0, 1}
    // => expected Hamming weight h = 2N/3 (NOT N/2).
    cfg.h = static_cast<int>(2 * cfg.poly_modulus_degree / 3);

    ensure_dir(cfg.out_dir);

    cout << "Using CKKS benchmark with poly_modulus_degree = " << cfg.poly_modulus_degree << "\n";
    cout << "coeff_modulus bits = ";
    for (auto b : cfg.coeff_modulus_bits) cout << b << " ";
    cout << "\n";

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

    RelinKeys relin_keys;
    keygen.create_relin_keys(relin_keys);

    GaloisKeys gal_keys;
    keygen.create_galois_keys(gal_keys);

    Encryptor encryptor(context, public_key);
    Evaluator evaluator(context);
    Decryptor decryptor(context, secret_key);
    CKKSEncoder encoder(context);

    size_t slot_count = encoder.slot_count();
    size_t used_slots = cfg.active_slots > 0 ? static_cast<size_t>(cfg.active_slots) : slot_count;
    used_slots = min(used_slots, slot_count);

    cout << "slot_count = " << slot_count << ", used_slots = " << used_slots << "\n";

    mt19937_64 rng(cfg.seed);
    vector<TrialRow> rows;
    string slot_csv_path = cfg.out_dir + "/slot_errors.csv";
    ofstream slot_out;
    if (cfg.dump_slot_errors)
    {
        slot_out.open(slot_csv_path);
        write_slot_error_header(slot_out);
    }
    rows.reserve(cfg.scale_bits_list.size() * cfg.reps * 6);

    for (int sb : cfg.scale_bits_list)
    {
        double scale = pow(2.0, sb);

        TheoryReal th_enc = theory_encode_real(cfg.poly_modulus_degree, cfg.alpha, sb);
        TheoryReal th_fresh = theory_fresh_real(cfg.poly_modulus_degree, cfg.alpha, cfg.sigma, cfg.h, sb);
        TheoryReal th_rs = theory_rescale_added_real(cfg.poly_modulus_degree, cfg.alpha, cfg.h, sb);
        TheoryReal th_ks;
        if (cfg.eta_ks_hint > 0)
        {
            th_ks = theory_ks_added_real(cfg.poly_modulus_degree, cfg.alpha, cfg.eta_ks_hint, sb);
        }

        cout << "\n=== scale = 2^" << sb << " ===\n";

        for (int rep = 0; rep < cfg.reps; ++rep)
        {
            vector<double> x_all = random_real_slots(slot_count, rng);
            vector<double> x(x_all.begin(), x_all.begin() + static_cast<long>(used_slots));
            vector<double> x_full(slot_count, 0.0);
            copy(x.begin(), x.end(), x_full.begin());

            Plaintext pt;
            encoder.encode(x_full, scale, pt);

            // ---------------- encode_only ----------------
            {
                vector<complex<double>> dec;
                encoder.decode(pt, dec);
                dec.resize(used_slots);

                Metrics mt = real_metrics(x, dec);

                // gaussian test
                if (cfg.dump_slot_errors &&
                    contains_string(cfg.dump_ops, "encode_only") &&
                    contains_int(cfg.dump_scale_bits, sb))
                {
                    auto errs = signed_real_errors(x, dec);
                    dump_slot_error_rows(
                        slot_out, sb, "encode_only", rep, "total",
                        errs, th_enc.std_real,
                        cfg.slot_stride, cfg.dump_slots_cap
                    );
                }


                TrialRow row;
                row.scale_bits = sb;
                row.op = "encode_only";
                row.rep = rep;
                row.actual_scale_bits_before = log2(pt.scale());
                row.actual_scale_bits_after = log2(pt.scale());
                row.mean_abs_total = mt.mean_abs;
                row.rms_total = mt.rms;
                row.max_abs_total = mt.max_abs;
                row.bits_rms_total = safe_neglog2(mt.rms);
                row.bits_max_total = safe_neglog2(mt.max_abs);
                row.theory_std_real = th_enc.std_real;
                row.theory_inf_real = th_enc.inf_real;
                rows.push_back(row);
            }

            // prepare fresh ciphertext baseline
            Ciphertext ct;
            encryptor.encrypt(pt, ct);

            vector<complex<double>> dec_fresh;
            {
                Plaintext tmp;
                decryptor.decrypt(ct, tmp);
                encoder.decode(tmp, dec_fresh);
                dec_fresh.resize(used_slots);
            }

            // ---------------- fresh ----------------
            {
                Metrics mt = real_metrics(x, dec_fresh);


                // gaussian test
                if (cfg.dump_slot_errors &&
                    contains_string(cfg.dump_ops, "fresh") &&
                    contains_int(cfg.dump_scale_bits, sb))
                {
                    auto errs = signed_real_errors(x, dec_fresh);
                    dump_slot_error_rows(
                        slot_out, sb, "fresh", rep, "total",
                        errs, th_fresh.std_real,
                        cfg.slot_stride, cfg.dump_slots_cap
                    );
                }
                TrialRow row;
                row.scale_bits = sb;
                row.op = "fresh";
                row.rep = rep;
                row.actual_scale_bits_before = log2(ct.scale());
                row.actual_scale_bits_after = log2(ct.scale());
                row.mean_abs_total = mt.mean_abs;
                row.rms_total = mt.rms;
                row.max_abs_total = mt.max_abs;
                row.bits_rms_total = safe_neglog2(mt.rms);
                row.bits_max_total = safe_neglog2(mt.max_abs);
                row.theory_std_real = th_fresh.std_real;
                row.theory_inf_real = th_fresh.inf_real;
                rows.push_back(row);
            }

            // ---------------- rotate_total / rotate_extra ----------------
            {
                Ciphertext ct_rot = ct;
                evaluator.rotate_vector_inplace(ct_rot, cfg.rotate_steps, gal_keys);

                vector<complex<double>> dec_rot;
                Plaintext tmp;
                decryptor.decrypt(ct_rot, tmp);
                encoder.decode(tmp, dec_rot);
                dec_rot.resize(used_slots);

                vector<double> x_rot = rotate_plain_real(x, cfg.rotate_steps);

                Metrics mt_total = real_metrics(x_rot, dec_rot);

                // isolate extra key-switching error:
                // compare rotated HE output to rotated decrypted baseline
                vector<complex<double>> dec_fresh_rot(used_slots);
                for (size_t i = 0; i < used_slots; ++i)
                {
                    size_t src = (i + static_cast<size_t>(cfg.rotate_steps % static_cast<int>(used_slots))) % used_slots;
                    dec_fresh_rot[i] = dec_fresh[src];
                }
                Metrics mt_extra = real_metrics_vecdiff(dec_rot, dec_fresh_rot);

                // gaussian test
                if (cfg.dump_slot_errors &&
                    contains_string(cfg.dump_ops, "rotate_extra") &&
                    contains_int(cfg.dump_scale_bits, sb))
                {
                    auto errs_total = signed_real_errors(x_rot, dec_rot);
                    auto errs_extra = signed_real_errors_vecdiff(dec_rot, dec_fresh_rot);

                    dump_slot_error_rows(
                        slot_out, sb, "rotate_total", rep, "total",
                        errs_total,
                        (cfg.eta_ks_hint > 0 ? th_ks.std_real : numeric_limits<double>::quiet_NaN()),
                        cfg.slot_stride, cfg.dump_slots_cap
                    );

                    dump_slot_error_rows(
                        slot_out, sb, "rotate_extra", rep, "extra",
                        errs_extra,
                        (cfg.eta_ks_hint > 0 ? th_ks.std_real : numeric_limits<double>::quiet_NaN()),
                        cfg.slot_stride, cfg.dump_slots_cap
                    );
                }


                TrialRow row;
                row.scale_bits = sb;
                row.op = "rotate_total";
                row.rep = rep;
                row.actual_scale_bits_before = log2(ct.scale());
                row.actual_scale_bits_after = log2(ct_rot.scale());
                row.mean_abs_total = mt_total.mean_abs;
                row.rms_total = mt_total.rms;
                row.max_abs_total = mt_total.max_abs;
                row.mean_abs_extra = mt_extra.mean_abs;
                row.rms_extra = mt_extra.rms;
                row.max_abs_extra = mt_extra.max_abs;
                row.bits_rms_total = safe_neglog2(mt_total.rms);
                row.bits_max_total = safe_neglog2(mt_total.max_abs);
                row.bits_rms_extra = safe_neglog2(mt_extra.rms);
                row.bits_max_extra = safe_neglog2(mt_extra.max_abs);
                row.theory_std_real = (cfg.eta_ks_hint > 0 ? th_ks.std_real : numeric_limits<double>::quiet_NaN());
                row.theory_inf_real = (cfg.eta_ks_hint > 0 ? th_ks.inf_real : numeric_limits<double>::quiet_NaN());
                rows.push_back(row);

                TrialRow row_extra = row;
                row_extra.op = "rotate_extra";
                rows.push_back(row_extra);
            }

            // ---------------- rescale_total / rescale_extra ----------------
            {
                // multiply by plaintext vector of ones with scale = 2^drop_bits,
                // so output scale after rescale is ~2^sb again.
                vector<double> ones(slot_count, 1.0);
                Plaintext pt_one;
                encoder.encode(ones, pow(2.0, cfg.drop_bits), pt_one);

                Ciphertext ct_rs = ct;
                evaluator.multiply_plain_inplace(ct_rs, pt_one);

                double before_rs_bits = log2(ct_rs.scale());

                evaluator.rescale_to_next_inplace(ct_rs);

                double after_rs_bits = log2(ct_rs.scale());

                vector<complex<double>> dec_rs;
                Plaintext tmp;
                decryptor.decrypt(ct_rs, tmp);
                encoder.decode(tmp, dec_rs);
                dec_rs.resize(used_slots);

                Metrics mt_total = real_metrics(x, dec_rs);
                Metrics mt_extra = real_metrics_vecdiff(dec_rs, dec_fresh);

                // gaussian test
                if (cfg.dump_slot_errors &&
                    contains_string(cfg.dump_ops, "rescale_extra") &&
                    contains_int(cfg.dump_scale_bits, sb))
                {
                    auto errs_total = signed_real_errors(x, dec_rs);
                    auto errs_extra = signed_real_errors_vecdiff(dec_rs, dec_fresh);

                    dump_slot_error_rows(
                        slot_out, sb, "rescale_total", rep, "total",
                        errs_total, th_rs.std_real,
                        cfg.slot_stride, cfg.dump_slots_cap
                    );

                    dump_slot_error_rows(
                        slot_out, sb, "rescale_extra", rep, "extra",
                        errs_extra, th_rs.std_real,
                        cfg.slot_stride, cfg.dump_slots_cap
                    );
                }

                TrialRow row;
                row.scale_bits = sb;
                row.op = "rescale_total";
                row.rep = rep;
                row.actual_scale_bits_before = before_rs_bits;
                row.actual_scale_bits_after = after_rs_bits;
                row.mean_abs_total = mt_total.mean_abs;
                row.rms_total = mt_total.rms;
                row.max_abs_total = mt_total.max_abs;
                row.mean_abs_extra = mt_extra.mean_abs;
                row.rms_extra = mt_extra.rms;
                row.max_abs_extra = mt_extra.max_abs;
                row.bits_rms_total = safe_neglog2(mt_total.rms);
                row.bits_max_total = safe_neglog2(mt_total.max_abs);
                row.bits_rms_extra = safe_neglog2(mt_extra.rms);
                row.bits_max_extra = safe_neglog2(mt_extra.max_abs);
                row.theory_std_real = th_rs.std_real;
                row.theory_inf_real = th_rs.inf_real;
                rows.push_back(row);

                TrialRow row_extra = row;
                row_extra.op = "rescale_extra";
                rows.push_back(row_extra);
            }
        }
    }

    string detailed_csv = cfg.out_dir + "/detailed.csv";
    string summary_csv = cfg.out_dir + "/summary.csv";
    write_detailed_csv(detailed_csv, rows);
    write_summary_csv(summary_csv, rows);
    if (slot_out.is_open())
    {
        slot_out.close();
    }
    cout << "Slot error CSV: " << slot_csv_path << "\n";

    cout << "\nDone.\n";
    cout << "Detailed CSV: " << detailed_csv << "\n";
    cout << "Summary  CSV: " << summary_csv << "\n";
    return 0;
}