#pragma once
#include "safetensors_parser.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

class MappedFile
{
private:
    const uint8_t *data_ = nullptr;
    size_t size_ = 0;
#ifdef _WIN32
    HANDLE hFile_ = INVALID_HANDLE_VALUES;
    HANDLE hMapping_ = nullptr;
#else
    int fd_ = -1;
#endif

public:
    // constructor open + map
    explicit MappedFile(const std::string &filepath)
    {
#ifdef _WIN32
        hFile_ = CreateFileA(
            filepath.c_str(), GENERIC_READ, FILE_SHARE_READ,
            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile_ == INVALID_HANDLE_VALUE)
        {
            throw std::runtime_error("mappedfile: CreateFileA failed for " + filepath);
        }

        LARGE_INTEGER file_size;
        if (!GetFileSizeEx(hFile_, &file_size))
        {
            closeHandle(hFile_); // Note: in image 1 this appears as closeHandle(hFile_); verify if CloseHandle or helper
            throw std::runtime_error("mappedfile: GetFileSizeEx failed");
        }
        size_ = static_cast<size_t>(file_size.QuadPart);

        hMapping_ = CreateFileMappingA(hFile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMapping_)
        {
            closeHandle(hFile_); // Verify if CloseHandle or helper
            throw std::runtime_error("mappedfile: CreateFileMappingA failed");
        }

        void *view = MapViewOfFile(hMapping_, FILE_MAP_READ, 0, 0, 0);
        if (!view)
        {
            CloseHandle(hMapping_);
            CloseHandle(hFile_);
            throw std::runtime_error("mappedfile: MapViewOfFile failed");
        }
        data_ = static_cast<const uint8_t *>(view);
#else
        fd_ = open(filepath.c_str(), O_RDONLY);
        if (fd_ < 0)
        {
            throw std::runtime_error("mappedfile: open failed for " + filepath);
        }

        struct stat st;
        if (fstat(fd_, &st) < 0)
        {
            close(fd_);
            throw std::runtime_error("mappedfile: fstat failed");
        }
        size_ = static_cast<size_t>(st.st_size);

        void *mapped = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped == MAP_FAILED)
        {
            close(fd_);
            throw std::runtime_error("mappedfile: mmap failed");
        }
        data_ = static_cast<const uint8_t *>(mapped);
#endif
    }

    // destructor
    ~MappedFile()
    {
#ifdef _WIN32
        if (data_)
        {
            UnmapViewOfFile(data_);
        }
        if (hMapping_)
        {
            CloseHandle(hMapping_);
        }
        if (hFile_ != INVALID_HANDLE_VALUE)
        {
            CloseHandle(hFile_);
        }
#else
        if (data_ && data_ != reinterpret_cast<uint8_t *>(MAP_FAILED))
        {
            munmap(const_cast<uint8_t *>(data_), size_);
        }
        if (fd_ >= 0)
        {
            close(fd_);
        }
#endif
    }

    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;

    MappedFile(MappedFile &&o) noexcept
        : data_(o.data_), size_(o.size_)
#ifdef _WIN32
          ,
          hFile_(o.hFile_), hMapping_(o.hMapping_)
#else
          ,
          fd_(o.fd_)
#endif
    {
#ifdef _WIN32
        o.hFile_ = INVALID_HANDLE_VALUE;
        o.hMapping_ = nullptr;
#else
        o.fd_ = -1;
#endif
        o.data_ = nullptr; // TODO: Verify exact reset lines (120-128) in image 4
        o.size_ = 0;
    }

    MappedFile &operator=(MappedFile &&o) noexcept
    {
        if (this != &o)
        {
            this->~MappedFile();
            new (this) MappedFile(std::move(o));
        }
        return *this;
    }

    // accessors
    const uint8_t *data() const { return data_; }
    size_t size() const { return size_; }

    // zero-copy typed tensor pointer
    template <typename T>
    const T *tensor_ptr(const TensorInfo &info) const
    {
        if (info.offset_end > size_)
        {
            throw std::out_of_range(
                "tensor '" + info.name + "' offset_end=" +
                std::to_string(info.offset_end) +
                " exceeds file size=" + std::to_string(size_));
        }
        return reinterpret_cast<const T *>(data_ + info.offset_start);
    }
};