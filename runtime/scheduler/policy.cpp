#include "features.hpp"
#include "runner.hpp"
#include "extra.hpp"
#include "tuned_rules.hpp"
#include "weights.hpp"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <numeric>

namespace ctx6 {
static thread_local Rules rules;
static thread_local unsigned request_no=0;
static thread_local FILE* sink=nullptr;
void Policy::begin(bool think) {
    ++request_no;
    runner.premium=-1;
    *this=Policy{};
    state.thinking=think;
    const char* value=std::getenv("QWEN_CONTEXT_D6");
    if (!value) return;
    int action=0;
    // Optional one-byte counterbalanced private benchmark control.
    if (!std::strcmp(value,"paired")) {
        const char* path=std::getenv("QWEN_CONTEXT_CTL");
        if (!path) return;
        auto f=std::fopen(path,"r");
        if (!f) return;
        int c=std::fgetc(f); action=c;
        std::fclose(f);
        if(c=='5' || c=='6') runner.premium=c=='5'?.08:.30;
        value=c=='Z'?"collect":(c=='9'||c=='A'||c=='B')?"scaled":c=='5'||c=='6'||c=='7'||c=='8'?"refit":c=='1'?"apply":c=='2'?"refit":c=='3'?"cautious":c=='4'?"shadow":"off";
    }
    if (!std::strcmp(value,"collect")) {
        auto path=std::getenv("CTX6_SYNTH_TRACE");
        if (!path) return;
        if(!sink) sink=std::fopen(path,"wbx");
        if(!sink) {std::perror("ctx6 trace");return;}
        capture=true;
        mode=Mode::shadow;
    }
    if (!std::strcmp(value,"scaled") || !std::strcmp(value,"refit") || !std::strcmp(value,"cautious") || !std::strcmp(value,"audit")) {
        mode=!std::strcmp(value,"audit")?Mode::shadow:Mode::apply;
        refit=true;
        rules.setup(!std::strcmp(value,"cautious"));
        rules.scaled=!std::strcmp(value,"scaled");
        if(mode==Mode::apply && std::strcmp(value,"cautious"))
            runner.premium=Rules::flag("CTX6_BRANCH_MS",runner.premium,0.,5.);
        if(action=='A') rules.price=1.18;
        if(action=='B') rules.price=.75;
        if(action=='7') {rules.limit=1;rules.price=1.12;rules.grow=0;}
        if(action=='8') {rules.limit=3;rules.price=.85;rules.cut=0;}
    }
    if (!std::strcmp(value,"shadow")) mode=Mode::shadow;
    if (!std::strcmp(value,"apply")) mode=Mode::apply;
}
int Policy::choose(int base,int64_t pos,const int32_t* ids,const float* p,double price) {
    pending=false;
    if (!enabled() || base<1 || base>6 || pos<1 || !(price>0) || !std::isfinite(price)) return base;
    bool has_gap=runner.pos==pos;
    for (int d=0;d<5;++d) {
        if (ids[d]<0 || size_t(ids[d])>=std::size(token_flags) || !(p[d]>0 && p[d]<=1)) return base;
        has_gap &= runner.id[d]==ids[d] && runner.p2[d]>=0 && runner.p2[d]<=p[d]+1e-5 &&
                   p[d]+runner.p2[d]<=1.00001;
    }
    // This model was trained on requests with a schema. Preserve plain text behavior.
    if(refit && (!has_gap || !catalog || pos>6144)) return base;
    bool use_new=refit && rules.use(state.phase(ids[0]));
    Prefix prefix(state);
    History history;
    if(capture) {
        trace[0]=request_no; trace[1]=emitted; trace[2]=pos; trace[3]=price;
        trace[4]=base; trace[5]=has_gap; trace[6]=catalog; trace[7]=had_schema;
    }
    double cumulative=0, survival=1, best=-1e20, adjustment=0;
    int pick=base;
    for (int n=1;n<=6;++n) {
        if (n>1) {
            const int d=n-2;
            State before=prefix.s;
            saved_phase[d]=before.phase(ids[d]);
            auto x=prefix.next(*this,pos,d,ids[d],p[d]);
            baseline[d]=prefix.survival;
            double z=0;
            if(!refit) {
                static_assert(std::size(weights)==std::tuple_size_v<decltype(x)>);
                if (has_gap) {
                    const int band=std::min(49,int(50*p[d]));
                    adjustment+=gap_weight[d]*(runner.p2[d]-mean_second[d][band]);
                }
                // Keep order across prefixes. Blend toward the measured D6 table
                // for inputs outside the context distribution of the trace.
                z=x[1]+std::inner_product(x.begin(),x.end(),weights,0.)
                           +std::clamp(adjustment,-.45,.45);
                double blend=pos>2048 ? .25 : .85;
                double est=prefix.survival+blend*(1./(1.+std::exp(-z))-prefix.survival);
                survival=std::min(survival,est);
            }
            if(capture || use_new) {
                const double second=has_gap?runner.p2[d]:0.;
                auto expanded=history.expand(x,before,*this,d,ids[d],p[d],second,pos);
                if(use_new) {
                    const double estimated=forecast(expanded,rules.scaled);
                    survival=std::min(survival,baseline[d]+rules.blend*(estimated-baseline[d]));
                }
                if(capture) {
                    trace[8]=expanded.size();
                    auto row=trace+16+128*d;
                    row[0]=ids[d]; row[1]=p[d]; row[2]=second; row[3]=saved_phase[d];
                    row[4]=baseline[d]; row[5]=survival; row[6]=before.age; row[7]=runner.alt[d];
                    std::copy(expanded.begin(),expanded.end(),row+8);
                }
            }
            if(refit) runner.surv[d]=use_new?survival:baseline[d];
            cumulative+=survival;
        }
        if(refit) {
            if(!use_new || std::abs(n-base)>rules.limit) continue;
            double value=rules.benefit(cumulative,price,n,base);
            if(value>best) { best=value;pick=n; }
            continue;
        }
        if (std::abs(n-base)>2) continue;
        double value=price*cumulative-qwen_d6::cost[n-1]-.10*std::abs(n-base);
        if (value>best) {best=value;pick=n;}
    }
    if(capture) trace[9]=pick;
    pending=true;
    ++calls; gaps+=has_gap; later+=pos>=600; markup+=state.tool;
    trims+=pick<base; grows+=pick>base; changes_late+=pos>=600 && pick!=base;
    return mode==Mode::apply?pick:base;
}
void Policy::completed(int width,int accepted,bool eos,bool literal,double ms) {
    if(literal) {
        since_schema=0; ++had_schema; schema_missed+=accepted<width-1;
        return;
    }
    if(!pending) return;
    if(capture) {
        trace[10]=width; trace[11]=accepted; trace[12]=eos; trace[13]=ms;
        trace[14]=reply; trace[15]=schema_missed;
        if(std::fwrite(trace,sizeof(trace),1,sink)!=1) std::perror("ctx6 trace");
    }
    if(eos) return;
    ++since_schema;
    last_width=width; last_accept=accepted;
    if(width>1) {
        int ph=saved_phase[0];
        const double err=double(accepted>0)-baseline[0];
        quick=.65*quick+.35*err;
        phase_err[ph]=.8*phase_err[ph]+.2*err;
    }
}
void Policy::finish() const {
    if(capture && sink) std::fflush(sink);
    std::fprintf(stderr,"ctx6 apply=%u calls=%u trims=%u grows=%u after600=%u changes600=%u tool=%u gaps=%u\n",
                 unsigned(mode==Mode::apply),calls,trims,grows,later,changes_late,markup,gaps);
}
}
