#pragma once
#include "strata/spec/ubtree.hpp"
#include "runner.hpp"
#include "calibration.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>

namespace d6tree {
using strata::spec::TreePlan;
struct Round {
    TreePlan plan{};
    int32_t path[TreePlan::kMaxT]{};
    int base=0;
    bool used=false;
    int walk(int n,int32_t* out,int32_t* history) {
        int32_t emitted[TreePlan::kMaxT]{};
        int a=strata::spec::walk_tree_greedy(plan,n,out,path,emitted);
        for(int i=0;i<=a;++i) {history[i]=plan.tok[path[i]];out[i]=emitted[i];}
        return a;
    }
};
// Spend a single row on an alternate leaf. Either swap the last primary row
// or pay for an extra row. Never check a continuation of the wrong branch.
struct Request {
    bool enabled=false;
    int64_t cap;
    int eligible=0,limited=0,trees=0,hits=0,extra=0,fail=0;
    Request(bool supported,int64_t limit):enabled(supported),cap(limit) {}
    ~Request() {
        if(ctx6::runner.premium>=0) std::fprintf(stderr,"fork6 eligible=%d limited=%d trees=%d hits=%d extra=%d oom=%d\n",eligible,limited,trees,hits,extra,fail);
    }
    void disable(Round& r) {r.used=false; enabled=false; ++fail;}
    void note(const Round& r,int rows,int a,const int32_t*) {
        ++trees;
        if(a>0 && r.path[a]==rows-1) ++hits;
        extra+=rows-r.base;
    }
    Round pick(int& rows,int64_t pos,int root,int vocab,int first,const float* prob,double price,int64_t remain,bool allowed) {
        using ctx6::runner;
        Round r;
        if(!allowed || !enabled || runner.premium<0 || runner.pos!=pos || runner.id[0]!=first ||
           rows<1 || rows>6 || remain<3 || root<0 || root>=vocab) return r;
        int room=strata::spec::ubtree_exact_qsa_cap(pos,cap,int(std::min<int64_t>(6,remain)));
        if(room<std::max(3,rows)) {++limited;return r;}
        ++eligible;
        double best=runner.premium;
        int where=-1,size=0;
        for(int n=std::max(3,rows);n<=std::min(rows+1,room);++n) {
            const double lost=n==rows ? runner.surv[rows-2] : 0.;
            for(int d=0;d<n-2;++d) {
                if(runner.alt[d]<0 || runner.alt[d]>=vocab || runner.alt[d]==runner.id[d])continue;
                const double prev=d?runner.surv[d-1]:1.;
                const double miss=std::max(0.,prev-runner.surv[d]);
                double recover=miss*std::clamp(double(runner.p2[d])/std::max(1e-5,1.-prob[d]),0.,1.);
                double gain=(recover-lost)*price-(qwen_d6::cost[n-1]-qwen_d6::cost[rows-1]);
                if(gain>best) {best=gain;where=d;size=n;}
            }
        }
        if(where<0)return r;
        auto& p=r.plan;
        p.T=size;
        p.tok[0]=root; p.parent[0]=-1; p.reach[0]=1;
        for(int i=1;i<size;++i) {
            bool alt=i==size-1;
            int parent=alt?where:i-1;
            int id=alt?runner.alt[parent]:runner.id[parent];
            if(id<0 || id>=vocab)return Round{};
            p.parent[i]=parent; p.tok[i]=id; p.depth[i]=p.depth[parent]+1;
            p.anc_mask[i]=p.anc_mask[parent]|(1u<<parent);
            p.reach[i]=p.reach[parent]*(alt?runner.p2[parent]:prob[parent]);
        }
        r.base=rows;r.used=true;rows=size;
        return r;
    }
};
}
