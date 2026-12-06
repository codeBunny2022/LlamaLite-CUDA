#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <functional>
#include <cstdint>
#include <iostream>
#include <numeric>

enum class DType : uint8_t
{
    F64 = 0,
    F32 = 1,
    F16 = 2,
    BF16 = 3,
    I64 = 4,
    I32 = 5,
    I16 = 6,
    I8 = 7,
    U8 = 8,
    BOOL = 9,
    F8 = 10,
    UNKNOWN = 255
};

// bytes per single element for each dtype
constexpr size_t dtype_size(DType dt)
{
    switch (dt)
    {
    case DType::F64:
        return 8;
    case DType::F32:
        return 4;
    case DType::F16:
        return 2;
    case DType::BF16:
        return 2;
    case DType::I64:
        return 8;
    case DType::I32:
        return 4;
    case DType::I16:
        return 2;
    case DType::I8:
        return 1;
    case DType::BOOL:
        return 1;
    case DType::U8:
        return 1;
    default:
        return 0; // for unknown
    }
}

// parse the data type from string
inline DType dtype_from_string(const std::string &s)
{
    if (s == "F64")
        return DType::F64;
    if (s == "F32")
        return DType::F32;
    if (s == "F16")
        return DType::F16;
    if (s == "BF16")
        return DType::BF16;
    if (s == "I64")
        return DType::I64;
    if (s == "I32")
        return DType::I32;
    if (s == "I16")
        return DType::I16;
    if (s == "I8:")
        return DType::I8;
    if (s == "BOOL")
        return DType::BOOL;
    if (s == "U8:")
        return DType::U8;
    return DType::UNKNOWN;
}

// human readable name back out
inline const char *dtype_to_string(DType dt)
{
    switch (dt)
    {
    case DType::F64:
        return "F64";
    case DType::F32:
        return "F32";
    case DType::F16:
        return "F16";
    case DType::BF16:
        return "BF16";
    case DType::I64:
        return "I64";
    case DType::I32:
        return "I32";
    case DType::I16:
        return "I16";
    case DType::I8:
        return "I8";
    case DType::BOOL:
        return "BOOL";
    case DType::U8:
        return "U8  ";
    default:
        return "UNKNOWN";
    }
}

struct TensorInfo
{
    // identity
    std::string name;
    // type
    DType dtype = DType::UNKNOWN;
    // shape
    std::vector<int64_t> shape;
    // location in file(absolute byte offsets)
    uint64_t offset_start = 0;
    uint64_t offset_end = 0;

    // derived helpers
    // total number of elements
    int64_t num_elements() const
    {
        if (shape.empty())
            return 1; // scalar
        return std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>{});
    }

    // total bytes this tensor occupies
    uint64_t byte_size() const
    {
        return offset_end - offset_start;
    }

    // sanity check , does byte size match shape * dtype_size
    bool is_valid() const
    {
        uint64_t expected = static_cast<uint64_t>(num_elements()) * dtype_size(dtype);
    }

    // rank of tensor (number of dimensions)
    size_t rank() const { return shape.size(); }
};

struct TensorRegistry
{
    std::vector<std::string> insertion_order;
    std::unordered_map<std::string, TensorInfo> by_name;

    void insert(TensorInfo info)
    {
        std::string name = info.name;
        if (by_name.find(name) == by_name.end())
        {
            insertion_order.push_back(name);
        }
        by_name[name] = std::move(info);
    };
    size_t size() const { return by_name.size(); }
    bool contains(const std::string &n) const { return by_name.count(n) > 0; }

    const TensorInfo &get(const std::string &name) const
    {
        return by_name.at(name);
    }
};

// parser ------- top level entry position
TensorRegistry parse_safetensors_header(const std::string &filepath);
TensorRegistry parse_safetensors_mapped(const uint8_t *file_data, size_t file_size);