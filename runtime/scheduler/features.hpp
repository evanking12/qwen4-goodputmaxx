#pragma once
#include "policy.hpp"
#include "calibration.hpp"
#include "classes.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>

namespace ctx6 {
// Classes are computed once from the exact Qwen tokenizer. No decoding on the hot path.
enum Flag { Number=1, Word=2, Punct=4, Whitespace=8, Markup=16, Newline=32,
            Open=64, Close=128, Fence=256, Special=512, NonAscii=1024, Bullet=2048 };
inline int flags(int t) {
    return t>=0 && size_t(t)<std::size(token_flags) ? token_flags[t] : 0;
}
inline int State::phase(int id) const {
    if(id==248058 || id==248059) return 1;
    if(tool) return segment;
    return thinking?6:code?7:braces>0?8:0;
}
inline void State::append(int t) {
    ++age;
    if (t==248058) {segment=1; age=0;}
    else if(t==248059 || t==248068 || t==248069) {segment=0; age=0;}
    else if(tool) {
        int old=segment;
        if(t==510) segment=5;
        else if(t==27 && segment!=4) segment=1;
        else if(t==28 && last==1628) segment=2;
        else if(t==28 && last==15704) segment=3;
        else if(t==29 && segment==2) segment=1;
        else if(t==29 && segment==3) segment=4;
        else if(t==198 && segment==4 && last!=29) segment=1;
        if(old!=segment) age=0;
    }
    const int f=flags(t);
    if (t==248068 || t==248069 || t==248058 || t==248059) {
        thinking=t==248068;
        tool=t==248058;
        code=false;
        braces=0;
    }
    if (f&Fence) code=!code;
    braces=std::clamp(braces+int(bool(f&Open))-int(bool(f&Close)),0,32);
    last=t;
}
inline double logit(double p) {
    p=std::clamp(p,0.0001,0.9999);
    return std::log(p/(1-p));
}
// Make the same prefix features in replay and online. Only consume hypothetical
// proposals in this copy. The real parser is advanced by emitted tokens alone.
struct Prefix {
    State s;
    double product=1, survival=1, least=1;
    int markup=0, repeated=0, special=0;
    explicit Prefix(const State& initial):s(initial) {}
    auto next(const Policy& policy, int64_t pos, int d, int id, double prob) {
        const int f=flags(id), prev=flags(s.last);
        product*=prob;
        least=std::min(least,prob);
        survival=std::min(survival,qwen_d6::calibration[d][std::min(9,int(10*product))]);
        markup+=bool(f&Markup);
        repeated+=(s.last==id);
        special+=bool(f&Special);
        const double depth=.25*d;
        double prior=logit(survival);
        const bool tool=s.tool || id==248058;
        auto x=std::array{
            1.,prior,logit(product)-prior,depth,depth*depth,prob,least,
            double(d==0), double(d==1), double(d==2), double(d==3),
            policy.recent,policy.errors[d],policy.recent*depth,
            std::clamp(std::log2(std::max<int64_t>(pos,1)/256.),-2.,3.),
            double(s.thinking), double(tool), double(s.code), double(s.braces>0),
            double(bool(f&Number)), double(bool(f&Word)),double(bool(f&Punct)),
            double(bool(f&Whitespace)),double(bool(f&Newline)),double(bool(f&Markup)),
            double(bool(f&NonAscii)),double(bool(f&Bullet)),double(bool(prev&Markup)),
            double(special>0),double(repeated>0), double(markup>0),
            tool*depth,tool*prior,tool*double(bool(f&Markup)),double(s.thinking)*depth
        };
        s.append(id);
        return x;
    }
};
// Compare predicted prefix survival with actual survival only on rows checked
// by Qwen. A lost prefix is a failure for all its later proposed positions,
// not an independent next-token training label for a discarded continuation.
inline void Policy::observe(int width,int accepted) {
    if (!pending) return;
    pending=false;
    if (width<=1 || width>6 || accepted<0 || accepted>=width) return;
    double residual=0;
    for (int d=0;d<width-1;++d) {
        const double error=double(accepted>d)-baseline[d];
        errors[d]=.88*errors[d]+.12*error;
        residual+=error;
    }
    recent=.88*recent+.12*residual/(width-1);
}
}
