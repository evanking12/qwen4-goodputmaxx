#pragma once
#include <array>
#include <cstdint>
namespace ctx6 {
enum class Mode { off, shadow, apply };
struct State {
    bool thinking=false, tool=false, code=false;
    int braces=0, last=-1, segment=0, age=0;
    // segment 0 outside, 1 tool formatting, 2 function, 3 field, 4 value, 5 closing tags
    int phase(int id) const;
    void append(int token);
};
struct Policy {
    State state{};
    int emitted=0, catalog=0, had_schema=0, schema_missed=0, since_schema=99;
    bool reply=false, capture=false, refit=false;
    unsigned char seen[8192]{};
    int last_accept=-1, last_width=0;
    double quick=0,phase_err[10]{};
    int saved_phase[5]{};
    float trace[16+5*128]{};
    void completed(int width, int accepted, bool eos, bool literal,double ms);
    template<class Id> void init(const Id* ids, int n, int plans) {
        catalog=plans;
        for(int i=n>4096?n-4096:0;i<n;++i) {
            int id=ids[i];
            if(id==248045 && i+1<n && (ids[i+1]==13766 || ids[i+1]==846)) reply=ids[i+1]==13766;
            seen[(unsigned)id%8192]|=1;
            if(i>=n-144) seen[(unsigned)id%8192]|=2;
        }
    }
    Mode mode=Mode::off;
    bool pending=false;
    unsigned calls=0, trims=0, grows=0, later=0, markup=0, gaps=0, changes_late=0;
    double recent=0, errors[5]{}, baseline[5]{};
    void begin(bool think);
    bool enabled() const { return mode!=Mode::off; }
    void append(int token) { state.append(token); ++emitted; seen[(unsigned)token%8192]|=4; }
    int choose(int base, int64_t pos, const int32_t* ids, const float* prob, double price);
    void observe(int width,int accepted);
    void finish() const;
};
}
