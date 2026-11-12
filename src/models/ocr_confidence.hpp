#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace file2md {
// Adapted from NumPy's float pairwise reduction in loops_utils.h.src.
// Copyright (c) NumPy Developers. BSD 3-Clause license:
// src/third_party/numpy/LICENSE.txt.
inline float ReferenceSumFloat32(const float* values,size_t count) {
    if(count<8) {
        float sum=-0.f;
        for(size_t i=0;i<count;++i)sum+=values[i];
        return sum;
    }
    if(count<=128) {
        float lanes[8];
        for(size_t j=0;j<8;++j)lanes[j]=values[j];
        size_t i=8;
        for(;i+7<count;i+=8)for(size_t j=0;j<8;++j)lanes[j]+=values[i+j];
        float sum=((lanes[0]+lanes[1])+(lanes[2]+lanes[3]))+
                  ((lanes[4]+lanes[5])+(lanes[6]+lanes[7]));
        for(;i<count;++i)sum+=values[i];
        return sum;
    }
    size_t split=count/2;
    split-=split%8;
    return ReferenceSumFloat32(values,split)+ReferenceSumFloat32(values+split,count-split);
}

inline float ReferenceCtcRowConfidence(const float* logits,size_t classes,float maximum) {
    std::vector<float> exponentials(classes);
    for(size_t c=0;c<classes;++c)exponentials[c]=std::exp(logits[c]-maximum);
    // Python explicitly rounds max + log(sum) to float32 before subtracting.
    // The mathematically equivalent reciprocal produces different thresholds.
    const float logsumexp=maximum+std::log(ReferenceSumFloat32(exponentials.data(),classes));
    return std::exp(maximum-logsumexp);
}

inline float ReferenceMeanConfidence(const std::vector<float>& scores) {
    return scores.empty()?1.f:ReferenceSumFloat32(scores.data(),scores.size())/float(scores.size());
}
} // namespace file2md
