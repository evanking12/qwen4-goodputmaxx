#include "tuned_rules.hpp"
#include "branch.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <iostream>
int main(int argc,char** argv) {
    assert(argc==2 || argc==3);
    FILE* f=std::fopen(argv[1],"rb");
    assert(f);
    std::array<float,656> sample;
    while(std::fread(sample.data(),sizeof(sample),1,f)==1) {
        double least=1;
        for(int d=0;d<5;d++) {
            std::array<double,116>x;
            std::copy_n(sample.data()+24+128*d,x.size(),x.data());
            least=std::min(least,ctx6::forecast(x,argc==3));
            std::fwrite(&least,sizeof(least),1,stdout);
        }
    }
    std::fclose(f);
    using ctx6::runner;
    runner.premium=.08;
    runner.pos=96;
    float p[]={.51,.92,.68,.95,.76};
    for(int i=0;i<5;i++){
        runner.id[i]=1+i;runner.alt[i]=11+i;
        runner.p2[i]=.9*(1.-p[i]);runner.surv[i]=.55-.1*i;
    }
    d6tree::Request test(true,100);
    int n=3;
    auto r=test.pick(n,96,99,1000,1,p,2.7,6,true);
    assert(r.used && n==4 && r.plan.tok[3]==11 && r.plan.parent[3]==0);
    int32_t out[4]={11,85,25,13},hist[4]={};
    int a=r.walk(n,out,hist);
    assert(a==1 && out[0]==11 && out[1]==13 && hist[0]==99 && hist[1]==11);
    test.note(r,n,a,runner.id);
    assert(test.hits==1);
    runner.pos=98;
    assert(!test.pick(n,98,99,1000,1,p,2.7,6,true).used);
    runner.pos=96;
    assert(!test.pick(n,96,99,1000,1,p,2.7,2,true).used);
    assert(!test.pick(n,96,99,1000,1,p,2.7,6,false).used);
    assert(!test.pick(n,95,99,1000,1,p,2.7,6,true).used);
}
