#include <cassert>
#include <iostream>
#include "dflash/kv_cache.hpp"

using Cache = dflash::KvCacheManager<uint16_t>;
int main() {
  for (auto layout : {dflash::KeyLayout::DimensionMajor, dflash::KeyLayout::RowMajor}) {
    for (bool alias : {false, true}) for (bool ring : {false, true}) {
      dflash::AotModelConfig config;
      config.context_len=64; config.max_cache_len=61; config.max_ar_len=16;
      config.num_layers=2; config.num_heads=2; config.head_dim=4; config.key_layout=layout;
      Cache narrow(config), wide(config);
      narrow.init(3); wide.init(16);
      const int rows=31, lanes=8;
      for (auto& layer : narrow.layers()) {
        for (int h=0;h<2;++h) for(int t=0;t<rows;++t) for(int d=0;d<4;++d) {
          const auto k=layout==dflash::KeyLayout::DimensionMajor ? (h*4+d)*61+t : (h*61+t)*4+d;
          layer.key_in.data()[k]=uint16_t(1+h*300+t*5+d);
          layer.value_in.data()[(h*61+t)*4+d]=uint16_t(2001+h*300+t*5+d);
        }
      }
      if(ring)narrow.enableRing(rows,0);
      if(alias) for(size_t i=0;i<2;++i) {
        wide.layers()[i].key_in.bindExternal(narrow.layers()[i].key_in.data(),61*lanes,false);
        wide.layers()[i].value_in.bindExternal(narrow.layers()[i].value_in.data(),61*lanes,false);
      }
      wide.importUnwrappedPrefix(narrow,rows,16,false);
      narrow.importUnwrappedPrefix(wide,rows,3,ring);
      for(auto& layer:narrow.layers())for(int h=0;h<2;++h)for(int t=0;t<61;++t)for(int d=0;d<4;++d){
        const auto k=layout==dflash::KeyLayout::DimensionMajor ? (h*4+d)*61+t : (h*61+t)*4+d;
        assert(layer.key_in.data()[k]==(t<rows ? 1+h*300+t*5+d : 0));
        assert(layer.value_in.data()[(h*61+t)*4+d]==(t<rows ? 2001+h*300+t*5+d : 0));
      }
      assert(narrow.ringEnabled()==ring);
      if(ring) assert(narrow.window().committedEnd()==rows && narrow.window().origin()==0);
      bool rejected=false;
      try { wide.importUnwrappedPrefix(narrow,49,16,false); } catch(const std::invalid_argument&) {rejected=true;}
      assert(rejected);
      narrow.enableRing(61,7);
      assert(!narrow.canExportUnwrappedPrefix(68));
      assert(!narrow.canExportUnwrappedPrefix(61));
    }
  }
  std::cout << "PASS: separate/aliased slots, both key layouts, ring/linear, padding and capacity guards\n";
}
