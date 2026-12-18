#pragma once
#include "tuned.hpp"
#include "scale.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <numeric>

namespace ctx6 {
struct Rules {
    double blend=1,price=1,cut=0,grow=0;
    int limit=2;
    bool tool_only=false,scaled=false;
    double costs[6]{};
    static double flag(const char* key,double fallback,double low,double high) {
        auto raw=std::getenv(key);
        if(!raw || !*raw) return fallback;
        char* end=nullptr;
        double a=std::strtod(raw,&end);
        return *end || !std::isfinite(a) || a<low || a>high ? fallback : a;
    }
    void setup(int variant) {
        auto row=choices[variant];
        blend=flag("CTX6_BLEND",row[0],0,1);
        price=flag("CTX6_PRICE",row[1],.6,1.5);
        cut=flag("CTX6_TRIM_MS",row[2],0,1);
        grow=flag("CTX6_GROW_MS",row[3],0,1);
        limit=int(flag("CTX6_LIMIT",row[4],0,5));
        tool_only=flag("CTX6_TOOL_ONLY",row[5],0,1)>=.5;
        std::copy_n(row+6,6,costs);
    }
    bool use(int phase) const {return !tool_only || (phase>=1 && phase<=5);}
    double benefit(double progress,double ms,int n,int base) const {
        return progress*price*ms-costs[n-1]-cut*std::max(0,base-n)-grow*std::max(0,n-base);
    }
};
template<class X>
inline double forecast(const X& x,bool scaled=false) {
    double z=x[1]+std::inner_product(std::begin(tuned_coef),std::end(tuned_coef),x.begin(),0.);
    for(int i=0;i<ntrees;++i) {
        int at=0;
        const auto& t=trees[i];
        while(t[at].f>=0) at=2*at+1+(x[t[at].f]>=t[at].value);
        z+=t[at].value;
    }
    if(scaled) z=scale_a*z+scale_b;
    return 1./(1.+std::exp(-std::clamp(z,-40.,40.)));
}
}
