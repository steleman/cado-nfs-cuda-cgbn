#ifndef CADO_LAS_OUTPUT_HPP
#define CADO_LAS_OUTPUT_HPP

#include <cstdio>
#include <string>

namespace cado::params {
struct cxx_param_list;
}
using cxx_param_list = cado::params::cxx_param_list;

struct las_output {
    int verbose = 1;
    FILE *output = nullptr;
    std::string outputname;
    explicit las_output(cxx_param_list & pl);
    void fflush() const;
    /* -wu-stream: close the current output and write to [name] from now
     * on, with the same header (command line, config flags) as at the
     * start. Call only while no thread writes to the output. */
    void reopen(std::string const & name);
    /* -wu-stream: close the output file now (a compressed one gets its
     * final name only then), and write to stderr until reopen() */
    void close();
    static void declare_usage(cxx_param_list & pl);
    static void configure_aliases(cxx_param_list &) { }
    static void configure_switches(cxx_param_list & pl);
    ~las_output();
  private:
    cxx_param_list * pl = nullptr;
  public:
    las_output(las_output const &) = delete;
    las_output(las_output &&) = delete;
    las_output& operator=(las_output const &) = delete;
    las_output& operator=(las_output &&) = delete;
};

/* used in verbose_output_print.
 *
 * This is a potential bug, as the channels are tied globally to FILE*
 * pointers. This should be fixed. (_channel_outputs in verbose.c)
 */
enum {
  output,
  ERROR_CHANNEL,
  STATS_CHANNEL,
  TRACE_CHANNEL,
  NR_CHANNELS /* This must be the last element of the enum */
};

#endif	/* CADO_LAS_OUTPUT_HPP */
