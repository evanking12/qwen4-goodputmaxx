#include "feedback.hpp"
#include "tuned_rules.hpp"
#include "features.hpp"
#include "runner.hpp"
#include "schema.hpp"
#include <cassert>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <random>
#include <iostream>
int main(){
    using namespace ctx6;
    Schema s;
    int32_t buf[7]={};
    for (auto bad:{"", "1", "1,1,2,198,248059,", "1,1,2,198,248058",
                   "1,1,2,198,248059,1","1,1,3,198,248320,248059","0,123","-9"}) {
        assert(!s.load(bad) && s.plans.empty());
    }
    // Two templates share a prefix, then take a value followed by a closing literal.
    assert(s.load("2,2,4,198,27,41,198,3,198,510,248059,2,4,198,27,42,198,3,198,510,248059"));
    assert(!s.propose(buf));
    s.append(Schema::open);
    assert(s.propose(buf)==3 && buf[0]==198 && buf[1]==27);
    s.append(198);s.append(27);assert(!s.propose(buf));
    s.append(41);assert(s.propose(buf)==2 && buf[0]==198);
    s.append(198);s.append(12345);assert(!s.propose(buf));
    s.append(198);assert(s.propose(buf)==3 && buf[0]==510 && buf[1]==Schema::close);
    s.append(511);assert(!s.propose(buf));
    s.append(Schema::close);assert(!s.active && !s.propose(buf));
    assert(s.load("1,1,10,198,1,2,3,4,5,6,7,8,248059"));
    s.append(Schema::open);assert(s.propose(buf)==8 && buf[6]==6);
    assert(!s.load("broken") && !s.active && !s.propose(buf));
    static_assert(std::size(token_flags)==248320);
    Policy p;
    int32_t ids[5]={248058,198,31,19,248059};
    float prob[5]={.92f,.88f,.8f,.82f,.7f};
    unsetenv("QWEN_CONTEXT_D6");
    p.begin(true);
    assert(!p.enabled() && p.choose(5,750,ids,prob,2.46)==5 && !p.pending);
    setenv("QWEN_CONTEXT_D6","shadow",1);
    p.begin(true);
    p.append(248069); assert(!p.state.thinking);
    assert(p.choose(5,680,ids,prob,2.46)==5 && p.pending && !p.state.tool);
    assert(!p.gaps && p.later==1);
    p.observe(5,0);
    assert(p.recent<0 && p.errors[3]<0 && p.errors[4]==0);
    p.append(248058);assert(p.state.tool);
    p.append(248059);assert(!p.state.tool);
    setenv("QWEN_CONTEXT_D6","apply",1);
    p.begin(false);
    assert(!p.state.tool && !p.state.thinking && p.recent==0 && p.calls==0);
    prob[3]=std::numeric_limits<float>::quiet_NaN();
    assert(p.choose(6,2000,ids,prob,2)==6 && !p.pending);
    std::mt19937 rng(45);
    qwen_d6::Feedback ref;
    unsigned count=0;
    for (int pos:{1,599,600,601,2048,2049,8192,32768,131066}){
        for (int trial=0;trial<800;trial++) {
            runner.pos=pos;
            for(int i=0;i<5;i++) {
                prob[i]=.5f+.0005f*(rng()%1001);
                ids[i]=rng()%248320;
                runner.id[i]=ids[i];
                runner.p2[i]=(1-prob[i])*.8f;
            }
            int baseline=ref.width(prob,5);
            int picked=p.choose(baseline,pos,ids,prob,2.46);
            assert(picked>=1 && picked<=6 && std::abs(picked-baseline)<=2 && p.pending);
            assert(p.gaps==++count);
            for (int d=1;d<5;d++) assert(p.baseline[d]<=p.baseline[d-1]);
            p.observe(picked,rng()%picked);
            assert(std::isfinite(p.recent) && std::abs(p.recent)<=1 && !p.pending);
        }
    }
    assert(p.changes_late>0 && p.later==5600 && p.grows && p.trims);
    runner.id[0]=-1;
    p.choose(4,131066,ids,prob,2);
    assert(p.gaps==count);
    // The published tool schedule is scaled with a 0.75 price multiplier.
    // A bare scaled engine otherwise falls back to the development fit's 0.94.
    unsetenv("CTX6_PRICE");
    Rules check;
    check.setup(0);
    assert(check.price==.94);
    setenv("CTX6_PRICE","0.75",1);
    check.setup(0);
    assert(check.price==.75 && check.limit==5 && check.blend==1);
    unsigned tuned_count=0, priced=0, different=0;
    for(auto mode:{"refit","scaled","audit","cautious"}) {
        setenv("QWEN_CONTEXT_D6",mode,1);
        p.begin(false);
        runner.pos=700;
        for(int j=0;j<5;j++) runner.id[j]=ids[j];
        assert(p.choose(5,700,ids,prob,2.4)==5 && !p.pending);
        int prompt[]={248045,846,198,248045,13766,198,248045,0,198};
        p.init(prompt,9,6);
        assert(p.reply);
        p.append(248058);
        p.append(27);p.append(1628);p.append(28);
        assert(p.state.segment==2);
        p.append(41);p.append(29);
        p.append(198);p.append(27);p.append(15704);p.append(28);
        assert(p.state.segment==3);
        p.append(80);p.append(29);p.append(198);
        assert(p.state.segment==4);
        p.completed(5,3,false,true,8.);
        assert(p.had_schema==1 && p.schema_missed==1 && p.quick==0);
        for(int pos:{2,599,600,601,1100,2049,4100,6144,6145,32768}) {
            for(int i=0;i<300;i++) {
                for(int j=0;j<5;j++) {
                    runner.id[j]=ids[j]=rng()%248320;
                    prob[j]=.1f+.0009f*(rng()%1001);
                    runner.p2[j]=.6f*std::min(prob[j],1-prob[j]);
                }
                runner.pos=pos;
                int original=ref.width(prob,5);
                int pick=p.choose(original,pos,ids,prob,2.5);
                assert(pick>=1 && pick<=6);
                if(pos>6144) { assert(pick==original && !p.pending);continue; }
                assert(p.pending);
                if(p.mode==Mode::shadow)assert(pick==original);
                for(int k=0;k<5;k++){
                    assert(runner.surv[k]>=0 && runner.surv[k]<=1);
                    if(k)assert(runner.surv[k]<=runner.surv[k-1]);
                }
                if (!std::strcmp(mode,"scaled")) {
                    // Independently price every prefix to catch lost overrides, off-by-one
                    // costs and accidental use of the multiplier on confidence itself.
                    auto best = [&](double multiplier) {
                        int width=1;
                        double progress=0, score=-1e20;
                        for(int n=1;n<=6;n++) {
                            if(n>1) progress+=runner.surv[n-2];
                            double v=multiplier*2.5*progress-qwen_d6::cost[n-1]
                                     -.06*std::max(original-n,0)-.08*std::max(n-original,0);
                            if(v>score) {score=v; width=n;}
                        }
                        return width;
                    };
                    assert(pick==best(.75));
                    ++priced;
                    different+=pick!=best(.94);
                }
                int a=rng()%pick;
                p.completed(pick,a,false,false,7.);
                p.observe(pick,a);
                ++tuned_count;
            }
        }
        runner.pos=501;runner.id[3]=-1;
        assert(p.choose(2,501,ids,prob,2.)==2 && !p.pending);
    }
    assert(priced==2400 && different>0);
    std::cout<<"Desktop price checks "<<priced<<", decisions distinct from 0.94 "<<different<<"\n";
    assert(tuned_count==9600);
    std::cout<<"Passed "<<tuned_count<<" tuned decisions, phase, schema outcomes and fallbacks.\n";
    std::cout<<"Passed "<<count<<" randomized decisions, schema, request reset, phase, shadow and invalid inputs.\n";
}
