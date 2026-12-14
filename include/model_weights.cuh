#pragma once
#include <unordered_map>
#include <string>
#include <vector>
#include <iomanip>
#include <iostream>
#include <tuple>
#include <utility>
#include <stdexcept>

#include "safetensors_parser.hpp"
#include "mapped_file.hpp"
#include "device_tensor.cuh"

class ModelWeights
{
private:
    std::unordered_map<std::string, DeviceTensor> weights_;
    std::vector<std::string> load_order_;
    std::string filepath_;
    size_t total_bytes_ = 0;
    uint32_t tensor_count_ = 0;

public:
    explicit ModelWeights(const std::string &filepath) : filepath_(filepath)
    {
        std::cout << "[ModelWights] Loading: " << filepath << "\n";
        MappedFile mf(filepath);
        std::cout << "[ModelWeights] File Size: " << mf.size() / (1024 * 1024) << "MB\n";

        TensorRegistry registry = parse_safetensors_mapped(mf.data(), mf.size());
        std::cout << "[ModelWeights] Tensors :" << registry.size() << "\n";
        std::cout << "[ModelWeights] Uploading to GPU...\n";

        for(const auto &name: registry.insertion_order)
        {
            const TensorInfo &info = registry.get(name);

            if(info.dtype==DType::UNKNOWN || info.byte_size()==0) continue;

            // piecewise construct: builds DeviceTensor in place
            // no temporary, no move, no copy
            weights_.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(name),
                std::forward_as_tuple(info,mf)
            );

            load_order_.push_back(name);
            total_bytes_+=info.byte_size();
            tensor_count_+=1;
        }

        // mapped file destroyed here, gpu data is safe

        std::cout<<"[ModelWeights] Done! VRAM used: "<<total_bytes_/(1024*1024)<<"MB\n\n";
    }


    // no copy, move ok
    ModelWeights(const ModelWeights &)=delete;
    ModelWeights &operator=(const ModelWeights &)=delete;
    ModelWeights(ModelWeights &&) = default;
    ModelWeights &operator=(ModelWeights &&) = default;
    ~ModelWeights() = default;

    // access
    DeviceTensor &get(const std::string &name)
    {
        auto it =  weights_.find(name);
        if(it==weights_.end()) throw std::runtime_error("[ModelWeights] Not Found: '"+name+"'");
        return it->second;
    }
    const DeviceTensor &get(const std::string &name) const
    {
        auto it =  weights_.find(name);
        if(it==weights_.end()) throw std::runtime_error("[ModelWeights] Not Found: '"+name+"'");
        return it->second;
    }

    DeviceTensor *find(const std::string &name)
    {
        auto it=weights_.find(name);
        return (it != weights_.end()) ? &it->second:nullptr;
    }
    bool contains(const std::string &n) const {return weights_.count(n)>0;}
    size_t size() const {return tensor_count_;}
    size_t total_bytes() const {return total_bytes_;}
    const std::vector<std::string> &names() const {return load_order_;}

    //summary
    void print_summary() const
    {
        std::cout<<"\n[ModelWeights] Summary\n";
        std::cout<<"File : "<<filepath_<<"\n";
        std::cout<<"Tensors : "<<tensor_count_<<"\n";
        std::cout<<"VRAM : "<<total_bytes_/(1024*1024)<<"MB\n\n";
        std::cout<<std::left;
        int idx=0;
        for (const auto &name:load_order_)
        {
            const DeviceTensor &dt=weights_.at(name);
            std::cout<<" ["<<std::setw(3)<<idx++<<"]"<<std::setw(55)<<name<<"dtype="<<std::setw(5)<<dtype_to_string(dt.dtype())<<" shape=[";
            for(size_t i=0;i<dt.info().shape.size();i++)
            {
                std::cout<<dt.info().shape[i];
                if(i+1<dt.info().shape.size())
                std::cout<<"'";
            }
            std::cout<<"]"<<dt.byte_size()<<"B\n";
        }
        std::cout<<"\n";
    }
    void inspect(const std::string &name,int n=5) const{
        std::cout<<"\n[Inspect] "<<name<<"\n";
        get(name).print_first_n(n);
    }
};