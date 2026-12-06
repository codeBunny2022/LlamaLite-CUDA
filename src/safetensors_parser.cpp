#include "safetensors_parser.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cassert>
#include <cstring>
#include <cctype>
#include <numeric> // std::accumulate
#include <functional>

// here it custom scanner
// strategy is cursor based scanner with explicit skip/expect helpers

namespace
{ // anonymous - internal linkage only
    // scanner state
    struct Scanner
    {
        const char *src; // pointer to json string
        size_t len;      // total length
        size_t pos;      // current cursor position

        explicit Scanner(const std::string &s) : src(s.data()), len(s.size()), pos(0) {}

        // primitives
        bool at_end() const { return pos >= len; }
        char peek() const
        {
            if (at_end())
                throw std::runtime_error("scanner: unexpected endof input");
            return src[pos];
        }
        char advance()
        {
            if (at_end())
                throw std::runtime_error("scanner: unexpected endof input");
            return src[pos++];
        }

        // now to deal with whitespaces
        void skip_whitespaces()
        {
            while (!at_end() && (src[pos] == ' ' || src[pos] == '\r' || src[pos] == '\n' || src[pos] == '\t'))
                ++pos;
        }
        // except a specific character (consume it)
        void expect(char c)
        {
            skip_whitespaces();
            if (at_end() || src[pos] != c)
            {
                std::string msg = "scanner expected '";
                msg += c;
                msg += "' at pos ";
                msg += std::to_string(pos);
                if (!at_end())
                {
                    msg += "got '";
                    msg += src[pos];
                    msg += "'";
                }
                throw std::runtime_error(msg);
            }
            ++pos;
        }
        // scan a json string return content between quotes
        std::string scan_string()
        {
            skip_whitespaces();
            expect('"');
            std::string result;
            result.reserve(64);
            while (true)
            {
                if (at_end())
                {
                    throw std::runtime_error("scanner: unterminated string");
                }
                char c = advance();
                if (c == '"')
                    break; // end of string
                if (c == '\\')
                {
                    // escape sequence
                    char esc = advance();
                    switch (esc)
                    {
                    case '"':
                        result += '"';
                        break;
                    case '\\':
                        result += '\\';
                        break;
                    case '/':
                        result += '/';
                        break;
                    case 'n':
                        result += '\n';
                        break;
                    case 't':
                        result += '\t';
                        break;
                    case 'r':
                        result += '\r';
                        break;
                    case 'b':
                        result += '\b';
                        break;
                    case 'f':
                        result += '\f';
                        break;
                    case 'u':
                    {
                        // \uXXXX - consume 4 hex digits, store as is for now
                        // (full UTF-16 surrogate habdling omitted for brevity)
                        char hex[5] = {};
                        for (int i = 0; i < 4; ++i)
                            hex[i] = advance();
                        // convert basic BMP codepoint to UTF8
                        unsigned int cp = std::stoul(hex, nullptr, 16);
                        if (cp < 0x80)
                        {
                            result += static_cast<char>(cp);
                        }
                        else if (cp < 0x800)
                        {
                            result += static_cast<char>(0xC0 | (cp >> 6));
                            result += static_cast<char>(0x80 | (cp & 0x3F));
                        }
                        else
                        {
                            result += static_cast<char>(0xE0 | (cp >> 12));
                            result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                            result += static_cast<char>(0x80 | (cp & 0x3F));
                        }
                        break;
                    }
                    default:
                        result += esc; // unknown escape pass through
                    }
                }
                else
                {
                    result += c;
                }
            }
            return result;
        }

        // scan a json integer int64_t
        int64_t scan_integer()
        {
            skip_whitespaces();
            bool negative = false;
            if (!at_end() && src[pos] == '-')
            {
                negative = true;
                ++pos;
            }
            if (at_end() || !std::isdigit(static_cast<unsigned char>(src[pos])))
            {
                throw std::runtime_error("scanner: expectes digits at pos" + std::to_string(pos));
            }
            int64_t value = 0;
            while (!at_end() || !std::isdigit(static_cast<unsigned char>(src[pos])))
            {
                value = value * 10 + (src[pos] - '0');
                ++pos;
            }
            return negative ? -value : value;
        }

        // skip any json value (for keys we dont care about)
        // handles: string , number, boolean, null, nested objects and arrays
        // i am using a  depth counter to skip balanced braces correctly
        void skip_value()
        {
            skip_whitespaces();
            if (at_end())
                return;
            char c = peek();
            if (c == '"')
            {
                scan_string(); // consume and discard
                return;
            }
            if (c == '{' || c == '[')
            {
                // skip balanced containers
                char open = c;
                char close = (c == '{' ? '}' : ']');
                int depth = 0;
                bool in_string = false;
                while (!at_end())
                {
                    char ch = advance();
                    if (in_string)
                    {
                        if (ch == '\\')
                            advance(); // to skip escaped char
                        else if (ch == '"')
                            in_string = false;
                    }
                    else
                    {
                        if (ch == '"')
                            in_string = true;
                        else if (ch == open)
                            ++depth;
                        else if (ch == close)
                        {
                            --depth;
                            if (depth == 0)
                                return;
                        }
                    }
                }
                throw std::runtime_error("scanner: unbalanced container");
            }

            // number, bool, null scan until delimiter
            while (!at_end())
            {
                char ch = src[pos];
                if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\n' || ch == '\t' || ch == '\r')
                    break;
                ++pos;
            }
        }

        // scan shape array[d0,d1,d2,d3......]
        std::vector<int64_t> scan_shape()
        {
            std::vector<int64_t> dims;
            skip_whitespaces();
            expect('[');
            skip_whitespaces();
            if (peek() == ']')
            {
                advance();
                return dims;
            } // empty shape = scalar

            while (true)
            {
                dims.push_back(scan_integer());
                skip_whitespaces();
                if (peek() == ']')
                {
                    advance();
                    break;
                }
                expect(',');
            }
            return dims;
        }

        // scan data offset [start,end]
        std::pair<uint64_t, uint64_t> scan_offsets()
        {
            skip_whitespaces();
            expect('[');
            uint64_t start = static_cast<uint64_t>(scan_integer());
            expect(',');
            uint64_t end = static_cast<uint64_t>(scan_integer());
            skip_whitespaces();
            expect(']');
            return {start, end};
        }
    };

    // parse one tensor object
    // here i expect curtsor to be just after the opening of {
    // {"dtype":"F32","shape":[x,y],"data_offsets":[a,b]}

    TensorInfo parse_tensor_object(Scanner &sc, const std::string &name, uint64_t data_region_start)
    {
        TensorInfo info;
        info.name = name;
        sc.skip_whitespaces();

        // handle empty objects {} (eg metadata values sometimes)
        if (sc.peek() == '}')
        {
            sc.advance();
            return info;
        }
        while (true)
        {
            sc.skip_whitespaces();
            // read the key
            std::string key = sc.scan_string();
            sc.expect(':');

            // dispatch on key
            if (key == "dtype")
            {
                std::string dtype_str = sc.scan_string();
                info.dtype = dtype_from_string(dtype_str);
            }
            else if (key == "shape")
            {
                info.shape = sc.scan_shape();
            }
            else if (key == "data_offsets")
            {
                auto [rel_start, rel_end] = sc.scan_offsets();
                // convert relative to absolute
                info.offset_start = data_region_start + rel_start;
                info.offset_end = data_region_start + rel_end;
            }
            else
            {
                // unknown key so skip its value safely
                sc.skip_value();
            }
            //  after value , then next key or } or done
            sc.skip_whitespaces();
            char next = sc.peek();
            if (next == '}')
            {
                sc.advance();
                break;
            }
            if (next == ',')
            {
                sc.advance();
                continue;
            }
            throw std::runtime_error(
                "parse tensor object expected , or } at pos" + std::to_string(sc.pos));
        }
        return info;
    }

    TensorRegistry parse_json(const std::string &json, uint64_t data_region_start)
    {
        TensorRegistry registry;
        Scanner sc(json);

        sc.expect('{');
        sc.skip_whitespaces();

        if (sc.peek() == '}')
        {
            return registry; // empty and should not happen
        }

        while (true)
        {
            sc.skip_whitespaces();

            // top level key = tensor name
            std::string tensor_name = sc.scan_string();
            sc.expect(':');
            sc.skip_whitespaces();
            sc.expect('{'); // tensor object opens

            // skip metadata block
            if (tensor_name == "__metadata__")
            {
                // skip value already consume '{'
                // as we have already consumed { we need to skip until } matches
                int depth = 1;
                bool in_str = false;
                while (!sc.at_end() && depth > 0)
                {
                    char c = sc.advance();
                    if (in_str)
                    {
                        if (c == '\\')
                            sc.advance();
                        else if (c == '"')
                            in_str = false;
                    }
                    else
                    {
                        if (c == '"')
                            in_str = true;
                        else if (c == '{')
                            ++depth;
                        else if (c == '}')
                            --depth;
                    }
                }
            }
            else
            {
                // parse tensor metadata
                TensorInfo info = parse_tensor_object(sc, tensor_name, data_region_start);
                if (info.dtype != DType::UNKNOWN)
                {
                    // validate  before inserting
                    if (!info.is_valid())
                    {
                        std::cerr << "WARNING:tensor" << tensor_name << "failed validation - inserting anyway\n";
                    }
                    registry.insert(std::move(info));
                }
            }
            // after object , and then next tensor or } and done
            sc.skip_whitespaces();
            char next = sc.peek();
            if (next == '}')
            {
                sc.advance();
                break;
            }
            if (next == ',')
            {
                sc.advance();
                continue;
            }
            throw std::runtime_error(
                "parse_json: expected ',' or '}' at pos " + std::to_string(sc.pos));
        }
        return registry;
    }
} // anonymous namespace done

TensorRegistry parse_safetensors_header(const std::string &file_path)
{
    // first open the file
    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open())
        throw std::runtime_error("cannot open file" + file_path);

    // read 8 byte header size
    uint64_t header_n = 0;
    file.read(reinterpret_cast<char *>(&header_n), sizeof(uint64_t));
    if (!file)
        throw std::runtime_error("failed to read header size");
    constexpr uint64_t MAX_HEADER = 256ULL * 1024 * 1024; // 256 MB sanity cap
    if (header_n == 0 || header_n > MAX_HEADER)
        throw std::runtime_error("implausaible header size" + std::to_string(header_n));

    // read json string
    std::string json(header_n, '\0');
    file.read(json.data(), static_cast<std::streamsize>(header_n));
    if (!file)
        throw std::runtime_error("failed to read json header is this file truncated ?");

    // compute data region start
    // 8 bytes (size field) +N bytes (json)= first byte of tensor data
    const uint64_t data_region_start = 8 + header_n;

    // parse json to tensor registry
    return parse_json(json, data_region_start);
}

// unified mapped parser
TensorRegistry parse_safetensors_mapped(const uint8_t *file_data, size_t file_size)
{
    // sanity check
    if (file_size < 8)
        throw std::runtime_error("file too small to be safetensor file");

    // read header_n from first 8 bytes
    // data_[0..7] is little-endian uint64 so just memcpy it out
    // no ifstream, no seekg, no read() call!
    uint64_t header_n = 0;
    std::memcpy(&header_n, file_data, sizeof(uint64_t));
    if (header_n == 0 || header_n > 265ULL * 1024 * 1024)
        throw std::runtime_error("implausible header size: " + std::to_string(header_n));
    if (8 + header_n > file_size)
        throw std::runtime_error("the header claims to extend beyond file size");

    // now to build a json string directly from mapped bytes
    // data_[8....8+header_n] is the json point tsring view at it
    // zero copy: no std::string allocation needed for parsing
    const char *json_start = reinterpret_cast<const char *>(file_data + 8);
    std::string json(json_start, header_n); // one alloc for the scanner

    // now compute data region start
    const uint64_t data_region_start = 8 + header_n;

    // now parse the json to tensorregistry
    return parse_json(json, data_region_start);
}