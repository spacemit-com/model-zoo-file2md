// NumPy 2.3.5 scalar aquicksort, adapted for private inference postprocessing.
// Original sorting algorithm by Charles R. Harris. NumPy BSD-3-Clause license:
// see src/third_party/numpy/LICENSE.txt. The scalar algorithm is also used on
// the target riscv64 host; equal votes must retain its exact partition order.
#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace file2md {
template<class T> std::vector<int> ReferenceArgSort(const std::vector<T> &values) {
  std::vector<int> out(values.size());std::iota(out.begin(),out.end(),0);
  if(out.size()<2)return out;
  auto less=[&](int a,int b){return values[a]<values[b] || (!(values[b]<=values[a]) && values[a]==values[a]);};
  struct Frame{int lo,hi,depth;};std::vector<Frame> stack;
  int lo=0,hi=int(out.size())-1,depth=int(std::log2(out.size()))*2;
  for(;;) {
    if(depth<0) {
      const int n=hi-lo+1;
      auto sift=[&](int root,int count,int item) {
        while(root<=count/2) {
          int child=root*2;
          if(child<count && less(out[lo+child-1],out[lo+child]))++child;
          if(!less(item,out[lo+child-1]))break;
          out[lo+root-1]=out[lo+child-1];root=child;
        }
        out[lo+root-1]=item;
      };
      for(int i=n/2;i>=1;--i)sift(i,n,out[lo+i-1]);
      for(int nleft=n;nleft>1;--nleft){const int item=out[lo+nleft-1];out[lo+nleft-1]=out[lo];sift(1,nleft-1,item);}
    } else {
      while(hi-lo>15) {
        const int mid=lo+(hi-lo)/2;
        if(less(out[mid],out[lo]))std::swap(out[mid],out[lo]);
        if(less(out[hi],out[mid]))std::swap(out[hi],out[mid]);
        if(less(out[mid],out[lo]))std::swap(out[mid],out[lo]);
        const int pivot=out[mid];int left=lo,right=hi-1;std::swap(out[mid],out[right]);
        for(;;){do{++left;}while(less(out[left],pivot));do{--right;}while(less(pivot,out[right]));if(left>=right)break;std::swap(out[left],out[right]);}
        std::swap(out[left],out[hi-1]);--depth;
        if(left-lo<hi-left){stack.push_back({left+1,hi,depth});hi=left-1;}
        else {stack.push_back({lo,left-1,depth});lo=left+1;}
      }
      for(int i=lo+1;i<=hi;++i){const int item=out[i];int j=i;while(j>lo && less(item,out[j-1])){out[j]=out[j-1];--j;}out[j]=item;}
    }
    if(stack.empty())break;
    const auto next=stack.back();stack.pop_back();lo=next.lo;hi=next.hi;depth=next.depth;
  }
  return out;
}
} // namespace file2md
