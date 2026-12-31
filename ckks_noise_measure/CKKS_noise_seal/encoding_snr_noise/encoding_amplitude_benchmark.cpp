#include <seal/seal.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>


// rm -rf build
// mkdir build && cd build
// cmake .. -DCMAKE_PREFIX_PATH=/usr/local
// cmake --build . -j
// ./encoding_amplitude_benchmark
// python3 ../plot_encoding_amplitude.py


using namespace std;
using namespace seal;

struct Config
{
    size_t poly_modulus_degree = 16384;
    vector<int> coeff_modulus_bits{ 60, 40, 40, 40, 40, 60 };

    // CKKS scale = 2^scale_bits
    int scale_bits = 30;

    // Monte-Carlo repeats per amplitude
    int reps = 100;

    // How many slots to actively fill with data (<= slot_count)
    size_t active_slots = 2048;

    // Test amplitudes; input slots sampled i.i.d. from Uniform[-amp, amp]
    vector<double> amplitudes{
        1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2,
        1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0
    };

    // Only dump per-slot signed errors for these amplitudes
    vector<double> dump_amplitudes{ 1e-3, 1e-1, 1.0, 10.0 };

    // For dumped per-slot errors, write every slot_stride-th slot
    size_t slot_stride = 1;

    // If >0, cap dumped slots to first dump_slots_cap slots
    size_t dump_slots_cap = 0;

    uint64_t seed = 20260318ULL;
    string out_dir = "../encoding_amp_out";
};

struct TrialMetrics
{
    double mean_abs = 0.0;
    double rms_err = 0.0;
    double max_abs = 0.0;

    double signal_rms = 0.0;
    double rel_rms = 0.0;
    double snr_db = 0.0;
};

struct OnlineStats
{
    size_t n = 0;
    double mean = 0.0;
    double M2 = 0.0;

    void push(double x)
    {
        n++;
        double delta = x - mean;
        mean += delta / static_cast<double>(n);
        double delta2 = x - mean;
        M2 += delta * delta2;
    }

    double variance() const
    {
        return (n > 1 ? M2 / static_cast<double>(n - 1) : 0.0);
    }

    double stddev() const
    {
        return std::sqrt(variance());
    }
};

struct SummaryRow
{
    double amplitude = 0.0;
    int reps = 0;

    double avg_mean_abs = 0.0;
    double avg_rms_err = 0.0;
    double avg_max_abs = 0.0;
    double avg_rel_rms = 0.0;
    double avg_snr_db = 0.0;

    double worst_max_abs = 0.0;
    double worst_rms_err = 0.0;

    double bits_avg_rms = 0.0;
    double bits_avg_max = 0.0;
    double bits_worst_rms = 0.0;
    double bits_worst_max = 0.0;

    // pooled over all dumped/processed slot errors at this amplitude
    double sample_std_slots = 0.0;

    // theory for real-only encoding error
    double theory_std_real = 0.0;
    double theory_rel_rms = 0.0;
    double theory_snr_db = 0.0;
};

static double safe_neglog2(double x)
{
    constexpr double eps = 1e-300;
    return -std::log2(std::max(x, eps));
}

static double safe_snr_db(double signal_rms, double noise_rms)
{
    constexpr double eps = 1e-300;
    return 20.0 * std::log10(std::max(signal_rms, eps) / std::max(noise_rms, eps));
}

static bool should_dump_amplitude(double amp, const vector<double> &dump_amps)
{
    for (double a : dump_amps)
    {
        double scale = std::max({1.0, std::abs(a), std::abs(amp)});
        if (std::abs(a - amp) <= 1e-12 * scale)
        {
            return true;
        }
    }
    return false;
}

static vector<double> random_uniform_slots(size_t slots, double amp, std::mt19937_64 &rng)
{
    std::uniform_real_distribution<double> dist(-amp, amp);
    vector<double> x(slots);
    for (size_t i = 0; i < slots; ++i)
    {
        x[i] = dist(rng);
    }
    return x;
}

static TrialMetrics compute_metrics_real_only(
    const vector<double> &ref,
    const vector<complex<double>> &decoded)
{
    if (ref.size() != decoded.size())
    {
        throw invalid_argument("size mismatch in compute_metrics_real_only");
    }

    TrialMetrics m;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double sig_sq = 0.0;

    for (size_t i = 0; i < ref.size(); ++i)
    {
        double e = decoded[i].real() - ref[i];
        double ae = std::abs(e);

        sum_abs += ae;
        sum_sq += e * e;
        sig_sq += ref[i] * ref[i];
        m.max_abs = std::max(m.max_abs, ae);
    }

    const double n = static_cast<double>(ref.size());
    m.mean_abs = sum_abs / n;
    m.rms_err = std::sqrt(sum_sq / n);
    m.signal_rms = std::sqrt(sig_sq / n);
    m.rel_rms = m.rms_err / std::max(m.signal_rms, 1e-300);
    m.snr_db = safe_snr_db(m.signal_rms, m.rms_err);
    return m;
}

static vector<double> signed_real_errors(
    const vector<double> &ref,
    const vector<complex<double>> &decoded)
{
    if (ref.size() != decoded.size())
    {
        throw invalid_argument("size mismatch in signed_real_errors");
    }

    vector<double> errs(ref.size());
    for (size_t i = 0; i < ref.size(); ++i)
    {
        errs[i] = decoded[i].real() - ref[i];
    }
    return errs;
}

static void write_detailed_header(ofstream &out)
{
    out << "amplitude,rep,scale_bits,actual_scale_bits,"
        << "mean_abs,rms_err,max_abs,signal_rms,rel_rms,snr_db,"
        << "bits_rms,bits_max,"
        << "theory_std_real,theory_rel_rms,theory_snr_db\n";
}

static void write_slot_header(ofstream &out)
{
    out << "amplitude,rep,scale_bits,slot,"
        << "x_ref,decoded_real,error_real,error_abs,"
        << "theory_std_real\n";
}

int main()
{
    Config cfg;

    std::filesystem::create_directories(cfg.out_dir);

    const string detailed_csv = cfg.out_dir + "/detailed.csv";
    const string summary_csv  = cfg.out_dir + "/summary.csv";
    const string slot_csv     = cfg.out_dir + "/slot_errors.csv";

    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(cfg.poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(cfg.poly_modulus_degree, cfg.coeff_modulus_bits));

    SEALContext context(parms, true, sec_level_type::tc128);
    auto first_ctx = context.first_context_data();
    if (!first_ctx)
    {
        cerr << "SEALContext creation failed.\n";
        return 1;
    }

    CKKSEncoder encoder(context);
    const size_t slot_count = encoder.slot_count();
    const size_t used_slots = std::min(cfg.active_slots, slot_count);
    const double scale = std::pow(2.0, cfg.scale_bits);

    cout << "poly_modulus_degree = " << cfg.poly_modulus_degree << "\n";
    cout << "slot_count = " << slot_count << ", used_slots = " << used_slots << "\n";
    cout << "scale = 2^" << cfg.scale_bits << " = " << scale << "\n";
    cout << "out_dir = " << cfg.out_dir << "\n";

    // Real-only encoding std:
    // empirical correction that matched your SEAL encode_only plots better:
    // std_real ≈ sqrt(N/12) / Δ
    const double theory_std_real_const =
        std::sqrt(static_cast<double>(cfg.poly_modulus_degree) / 12.0) / scale;

    std::mt19937_64 rng(cfg.seed);

    ofstream detail_out(detailed_csv);
    write_detailed_header(detail_out);
    detail_out << setprecision(17);

    ofstream slot_out(slot_csv);
    write_slot_header(slot_out);
    slot_out << setprecision(17);

    vector<SummaryRow> summary;

    for (double amp : cfg.amplitudes)
    {
        cout << "Running amplitude = " << amp << " ...\n";

        double sum_mean_abs = 0.0;
        double sum_rms_err = 0.0;
        double sum_max_abs = 0.0;
        double sum_rel_rms = 0.0;
        double sum_snr_db = 0.0;

        double worst_max_abs = 0.0;
        double worst_rms_err = 0.0;

        OnlineStats slot_err_stats;

        for (int rep = 0; rep < cfg.reps; ++rep)
        {
            vector<double> x = random_uniform_slots(used_slots, amp, rng);

            vector<double> x_full(slot_count, 0.0);
            std::copy(x.begin(), x.end(), x_full.begin());

            Plaintext pt;
            encoder.encode(x_full, scale, pt);

            vector<complex<double>> decoded;
            encoder.decode(pt, decoded);
            decoded.resize(used_slots);

            TrialMetrics tm = compute_metrics_real_only(x, decoded);
            auto errs = signed_real_errors(x, decoded);

            for (double e : errs)
            {
                slot_err_stats.push(e);
            }

            sum_mean_abs += tm.mean_abs;
            sum_rms_err += tm.rms_err;
            sum_max_abs += tm.max_abs;
            sum_rel_rms += tm.rel_rms;
            sum_snr_db += tm.snr_db;

            worst_max_abs = std::max(worst_max_abs, tm.max_abs);
            worst_rms_err = std::max(worst_rms_err, tm.rms_err);

            const double theory_rel_rms =
                theory_std_real_const / std::max(tm.signal_rms, 1e-300);
            const double theory_snr_db =
                safe_snr_db(tm.signal_rms, theory_std_real_const);

            detail_out
                << amp << ","
                << rep << ","
                << cfg.scale_bits << ","
                << std::log2(pt.scale()) << ","
                << tm.mean_abs << ","
                << tm.rms_err << ","
                << tm.max_abs << ","
                << tm.signal_rms << ","
                << tm.rel_rms << ","
                << tm.snr_db << ","
                << safe_neglog2(tm.rms_err) << ","
                << safe_neglog2(tm.max_abs) << ","
                << theory_std_real_const << ","
                << theory_rel_rms << ","
                << theory_snr_db << "\n";

            if (should_dump_amplitude(amp, cfg.dump_amplitudes))
            {
                size_t limit = errs.size();
                if (cfg.dump_slots_cap > 0)
                {
                    limit = std::min(limit, cfg.dump_slots_cap);
                }

                for (size_t i = 0; i < limit; i += cfg.slot_stride)
                {
                    slot_out
                        << amp << ","
                        << rep << ","
                        << cfg.scale_bits << ","
                        << i << ","
                        << x[i] << ","
                        << decoded[i].real() << ","
                        << errs[i] << ","
                        << std::abs(errs[i]) << ","
                        << theory_std_real_const << "\n";
                }
            }
        }

        SummaryRow row;
        row.amplitude = amp;
        row.reps = cfg.reps;
        row.avg_mean_abs = sum_mean_abs / cfg.reps;
        row.avg_rms_err  = sum_rms_err  / cfg.reps;
        row.avg_max_abs  = sum_max_abs  / cfg.reps;
        row.avg_rel_rms  = sum_rel_rms  / cfg.reps;
        row.avg_snr_db   = sum_snr_db   / cfg.reps;

        row.worst_max_abs = worst_max_abs;
        row.worst_rms_err = worst_rms_err;

        row.bits_avg_rms   = safe_neglog2(row.avg_rms_err);
        row.bits_avg_max   = safe_neglog2(row.avg_max_abs);
        row.bits_worst_rms = safe_neglog2(row.worst_rms_err);
        row.bits_worst_max = safe_neglog2(row.worst_max_abs);

        row.sample_std_slots = slot_err_stats.stddev();

        row.theory_std_real = theory_std_real_const;

        // For Uniform[-amp, amp], signal RMS = amp / sqrt(3)
        const double signal_rms_theory = amp / std::sqrt(3.0);
        row.theory_rel_rms = theory_std_real_const / std::max(signal_rms_theory, 1e-300);
        row.theory_snr_db = safe_snr_db(signal_rms_theory, theory_std_real_const);

        summary.push_back(row);
    }

    ofstream summary_out(summary_csv);
    summary_out << "amplitude,reps,scale_bits,"
                << "avg_mean_abs,avg_rms_err,avg_max_abs,avg_rel_rms,avg_snr_db,"
                << "worst_max_abs,worst_rms_err,"
                << "bits_avg_rms,bits_avg_max,bits_worst_rms,bits_worst_max,"
                << "sample_std_slots,"
                << "theory_std_real,theory_rel_rms,theory_snr_db,"
                << "std_ratio_sample_over_theory\n";
    summary_out << setprecision(17);

    for (const auto &r : summary)
    {
        summary_out
            << r.amplitude << ","
            << r.reps << ","
            << cfg.scale_bits << ","
            << r.avg_mean_abs << ","
            << r.avg_rms_err << ","
            << r.avg_max_abs << ","
            << r.avg_rel_rms << ","
            << r.avg_snr_db << ","
            << r.worst_max_abs << ","
            << r.worst_rms_err << ","
            << r.bits_avg_rms << ","
            << r.bits_avg_max << ","
            << r.bits_worst_rms << ","
            << r.bits_worst_max << ","
            << r.sample_std_slots << ","
            << r.theory_std_real << ","
            << r.theory_rel_rms << ","
            << r.theory_snr_db << ","
            << (r.sample_std_slots / std::max(r.theory_std_real, 1e-300))
            << "\n";
    }

    cout << "Wrote: " << detailed_csv << "\n";
    cout << "Wrote: " << summary_csv << "\n";
    cout << "Wrote: " << slot_csv << "\n";
    return 0;
}