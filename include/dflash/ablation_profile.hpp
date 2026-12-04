#pragma once
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
namespace ablation {
inline bool flag(const char* name) { const char* p = std::getenv(name); return p && std::strcmp(p,"1")==0; }
enum Stage { Graph, Selection, Staging, KV, Feature, Auxiliary, Other, Count };
inline const char* names[] = {"graph", "selection", "staging", "kv", "feature", "auxiliary", "other"};
using Clock = std::chrono::steady_clock;
struct Record { long long position; long long emitted=0, accepted=0; double total=0; std::array<double,Count> ms{}; std::array<size_t,Count> bytes{}; };
inline thread_local bool active=false;
inline thread_local std::array<double,Count> times{};
inline thread_local std::array<size_t,Count> bytes{};
inline thread_local std::vector<Record> records;
struct Scope;
inline thread_local Scope* parent=nullptr;
struct Scope {
 Stage stage; bool enabled; Clock::time_point start; double children=0; Scope* outer;
 explicit Scope(Stage s):stage(s),enabled(active),start(Clock::now()),outer(parent) {if(enabled) parent=this;}
 ~Scope() {if(!enabled)return; double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count(); times[stage]+=ms-children; if(outer)outer->children+=ms; parent=outer;}
};
inline void copied(Stage s,size_t n) {if(active)bytes[s]+=n;}
inline void begin() {active=true; times={}; bytes={}; records.clear(); records.reserve(512); parent=nullptr;}
struct Round {
 long long position; long long emitted=0,accepted=0; Clock::time_point start=Clock::now(); std::array<double,Count> before=times; std::array<size_t,Count> before_bytes=bytes;
 explicit Round(long long p):position(p){}
 ~Round(){Record r; r.position=position; r.emitted=emitted; r.accepted=accepted; r.total=std::chrono::duration<double,std::milli>(Clock::now()-start).count(); double measured=0; for(int i=0;i<Count;++i){r.ms[i]=times[i]-before[i];r.bytes[i]=bytes[i]-before_bytes[i];measured+=r.ms[i];}r.ms[Other]+=r.total-measured;records.push_back(r);}
};
inline void report() {active=false; for(size_t j=0;j<records.size();++j){const auto&r=records[j];std::cout<<"[ablation-round] round="<<j<<" position="<<r.position<<" emitted="<<r.emitted<<" accepted="<<r.accepted<<" total_ms="<<r.total;for(int i=0;i<Count;++i)std::cout<<" "<<names[i]<<"_ms="<<r.ms[i]<<" "<<names[i]<<"_bytes="<<r.bytes[i];std::cout<<'\n';}}
}
