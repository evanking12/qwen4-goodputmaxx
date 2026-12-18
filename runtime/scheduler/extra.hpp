#pragma once
#include "features.hpp"
#include <tuple>
#include <utility>
namespace ctx6 {
struct History {
    double sum_second=0, sum_margin=0, weak=1;
    int syntax=0, echoed=0, digits=0, changes=0, first=-1;
    template<class A>
    auto expand(const A& x,const State& s,const Policy& q,int d,int id,double p,double second,int64_t pos) {
        const int ph=s.phase(id), f=flags(id), prev=flags(s.last);
        const int seen=q.seen[unsigned(id)%8192];
        const double depth=.25*d, margin=p-second;
        const bool syntax_token=id==27 || id==29 || id==28 || id==15704 || id==1628 || id==510 || id==198;
        sum_second+=second;
        sum_margin+=margin;
        weak=std::min(weak,margin);
        syntax+=syntax_token;
        echoed+=bool(seen&2);
        digits+=bool(f&Number);
        if(d==0) first=ph;
        changes+=(first!=ph);
        bool within=s.tool, after=q.since_schema<=1;
        const double ratio=std::log((.0005+p)/(.0005+second));
        auto extra=std::array{
            second,margin,ratio,second/(p+.00001),sum_second,weak,sum_margin/(d+1),
            double(p>=.9),double(p>=.99),double(p>=.999),double(p<.5),double(p<.7),
            double(ph==1),double(ph==2),double(ph==3),double(ph==4),double(ph==5),
            double(first==1),double(first==2),double(first==3),double(first==4),double(first==5),
            double(changes>0),double(s.age==0),double(s.age<=2),double(q.reply),double(q.catalog>0),
            std::min(1.,q.catalog/12.),double(pos>=1024),double(pos>=2048),
            double(q.emitted<8),double(q.emitted<32),double(q.emitted>=96),
            double(q.had_schema>0),double(q.schema_missed>0),double(after),
            double(q.since_schema==0),double(q.last_accept==0),double(q.last_width>1 && q.last_accept+1==q.last_width),
            q.quick,q.phase_err[ph],q.quick-q.recent,
            double(syntax_token),double(syntax>0),double(id==198),double(id==510),double(id==27),double(id==15704),
            double(id==29),double(id==248058),double(id==248059),double(id==248069),double(id==248046),
            double(bool(seen&1)),double(bool(seen&2)),double(bool(seen&4)),double(echoed==d+1),
            double(bool(prev&Number)),double(bool(prev&Newline)),double(digits>0),
            double(bool(f&Open)),double(bool(f&Close)),double(bool(f&Fence)),
            within*second,within*double(syntax_token),within*double(bool(seen&2)),
            within*double(p>=.90),within*double(id==198),within*double(bool(f&Number)),
            double(ph==4)*depth,double(ph==4)*x[1],double(ph==4)*double(id==198),
            double(ph==2)*x[1],double(ph==3)*x[1],double(ph==1)*x[1],
            double(q.reply)*depth,double(q.reply)*x[1],double(q.schema_missed>0)*depth,
            double(after)*depth,double(syntax>0)*depth,double(echoed==d+1)*x[1]
        };
        std::array<double,std::tuple_size_v<A>+std::tuple_size_v<decltype(extra)>> result;
        std::copy(extra.begin(),extra.end(),std::copy(x.begin(),x.end(),result.begin()));
        static_assert(result.size()<=120);
        return result;
    }
};
}
