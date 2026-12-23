#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <string_view>
#include <optional>
#include <unordered_map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wb {
// Rules use heterogeneous targets (zone/index pairs, card ids and objects).
// Lists and field objects share identity. Copying a modified hand card preserves
// its integer id and carries a separate set of bonuses.
struct Storage;
struct Record;
struct V {
    enum Kind { Nil, Integer, Boolean, Text, List, Set, Map, Object, Card } kind = Nil;
    int n = 0;
    std::shared_ptr<Storage> data;
    V() = default;
    V(int x) : kind(Integer), n(x) {}
    V(bool x) : kind(Boolean), n(x) {}
    V(const char *s);
    V(std::string s);
    static V make(Kind k);
    bool numeric() const { return kind == Integer || kind == Boolean || kind == Card; }
    int number() const {
        if (!numeric())
            throw std::runtime_error("expected number: " + json());
        return n;
    }
    std::string key() const;
    explicit operator bool() const;
    Record &state() const;
    bool is_record() const { return kind == Object || kind == Card; }
    V field(std::string_view name) const;
    template <size_t N> V at(const char (&name)[N]) const { return field({name, N - 1}); }
    V at(V k) const;
    V get(V k, V fallback) const;
    V get(V k) const { return get(k, V()); }
    void put(V k, V v) const;
    bool has(V k) const;
    int size() const;
    V copy() const;
    V slice(int lo, int hi = INT32_MAX) const;
    V append(V v) const;
    V extend(V v) const;
    V pop(V k = -1) const;
    V pop(V k, V fallback) const;
    V remove(V v) const;
    V insert(V k, V v) const;
    V add(V v) const;
    V index(V v) const;
    V clear() const;
    V values() const;
    V items() const;
    V splitlines() const;
    bool startswith(V s) const;
    std::string json() const;
};
struct Storage {
    std::string text;
    std::vector<V> seq;
};
struct Dictionary : Storage {
    std::map<std::string, V> fields;
};
inline V V::make(Kind k) {
    V v;
    v.kind = k;
    if (k == Map)
        v.data = std::make_shared<Dictionary>();
    else
        v.data = std::make_shared<Storage>();
    return v;
}
inline V::V(std::string s) : V(make(Text)) { data->text = std::move(s); }
inline V::V(const char *s) : V(std::string(s)) {}
inline V seq(std::initializer_list<V> args = {}) {
    V v = V::make(V::List);
    v.data->seq = args;
    return v;
}
inline V dict(std::initializer_list<std::pair<V, V>> args = {}) {
    V v = V::make(V::Map);
    for (auto &kv : args)
        v.put(kv.first, kv.second);
    return v;
}
#include "objects.inc"
inline Record &V::state() const { return static_cast<Record &>(*data); }
inline V V::field(std::string_view name) const {
    if (is_record())
        return state().read(name, {}, true);
    return at(V(std::string(name)));
}
inline std::string V::key() const { return kind == Text ? data->text : std::to_string(number()); }
inline int V::size() const {
    if (!data)
        return 0;
    if (kind == Text)
        return int(data->text.size());
    if (kind == Map)
        return int(static_cast<Dictionary &>(*data).fields.size());
    return int(data->seq.size());
}
inline V::operator bool() const { return numeric() ? n != 0 : kind == Object || size() != 0; }
inline bool operator==(V a, V b) {
    if (a.numeric() && b.numeric())
        return a.n == b.n;
    if (a.kind != b.kind)
        return false;
    if (a.data == b.data)
        return true;
    if (a.kind == V::Text)
        return a.data->text == b.data->text;
    if (a.kind == V::List)
        return a.data->seq == b.data->seq;
    return false;
}
inline bool same(V a, V b) { return a.kind == b.kind && a.data == b.data && a.n == b.n; }
inline bool operator!=(V a, V b) { return !(a == b); }
inline bool operator<(V a, V b) { return a.number() < b.number(); }
inline bool operator>(V a, V b) { return b < a; }
inline bool operator>=(V a, V b) { return !(a < b); }
inline bool operator<=(V a, V b) {
    if (a.kind == V::Set) {
        for (auto v : a.data->seq)
            if (!b.has(v))
                return false;
        return true;
    }
    return !(b < a);
}
inline V V::copy() const {
    V v = *this;
    if (is_record())
        v.data = state().clone();
    else if (kind == Map)
        v.data = std::make_shared<Dictionary>(static_cast<Dictionary &>(*data));
    else if (data)
        v.data = std::make_shared<Storage>(*data);
    return v;
}
inline V V::get(V k, V fallback) const {
    if (is_record())
        return state().read(k.key(), fallback, false);
    if (kind != Map)
        return fallback;
    auto it = static_cast<Dictionary &>(*data).fields.find(k.key());
    return it == static_cast<Dictionary &>(*data).fields.end() ? fallback : it->second;
}
inline V V::at(V k) const {
    if (kind == List || kind == Set) {
        int i = k.number();
        return data->seq.at(i < 0 ? size() + i : i);
    }
    if (is_record())
        return field(k.key());
    if (kind != Map || !static_cast<Dictionary &>(*data).fields.count(k.key()))
        throw std::runtime_error("missing field " + k.key());
    return get(k);
}
inline void V::put(V k, V v) const {
    if (!data)
        throw std::runtime_error("cannot set " + k.key());
    if (kind == List) {
        int i = k.number();
        data->seq.at(i < 0 ? size() + i : i) = v;
        return;
    }
    if (is_record())
        return state().write(k.key(), v);
    if (kind != Map)
        throw std::runtime_error("not a dictionary");
    if (!static_cast<Dictionary &>(*data).fields.count(k.key()))
        data->seq.push_back(k);
    static_cast<Dictionary &>(*data).fields[k.key()] = v;
}
inline bool V::has(V k) const {
    if (!data)
        return false;
    if (is_record())
        return get(k).kind != Nil;
    if (kind == Map)
        return static_cast<Dictionary &>(*data).fields.count(k.key());
    if (kind == Text)
        return data->text.find(k.key()) != std::string::npos;
    return std::find(data->seq.begin(), data->seq.end(), k) != data->seq.end();
}
inline V V::slice(int lo, int hi) const {
    V r = seq();
    for (int i = lo; i < std::min(size(), hi); i++)
        r.append(at(i));
    return r;
}
inline V V::append(V v) const {
    data->seq.push_back(v);
    return {};
}
inline V V::extend(V v) const {
    for (auto x : v.data->seq)
        append(x);
    return {};
}
inline V V::add(V v) const {
    if (!has(v))
        append(v);
    return {};
}
inline V V::pop(V k) const {
    V old = at(k);
    if (kind == Map) {
        static_cast<Dictionary &>(*data).fields.erase(k.key());
        auto &s = data->seq;
        s.erase(std::find(s.begin(), s.end(), k));
    } else {
        int i = k.number();
        data->seq.erase(data->seq.begin() + (i < 0 ? size() + i : i));
    }
    return old;
}
inline V V::pop(V k, V fallback) const { return has(k) ? pop(k) : fallback; }
inline V V::index(V v) const {
    auto &s = data->seq;
    auto it = std::find(s.begin(), s.end(), v);
    if (it == s.end())
        throw std::runtime_error("missing element");
    return int(it - s.begin());
}
inline V V::remove(V v) const {
    pop(index(v));
    return {};
}
inline V V::insert(V k, V v) const {
    data->seq.insert(data->seq.begin() + std::clamp(k.number(), 0, size()), v);
    return {};
}
inline V V::clear() const {
    data->seq.clear();
    if (kind == Map)
        static_cast<Dictionary &>(*data).fields.clear();
    return {};
}
inline V V::values() const {
    V r = seq();
    for (auto k : data->seq)
        r.append(at(k));
    return r;
}
inline V V::items() const {
    if (is_record())
        return state().entries();
    if (kind != Map)
        throw std::runtime_error("expected map");
    V r = seq();
    for (auto &kv : static_cast<Dictionary &>(*data).fields)
        r.append(seq({kv.first, kv.second}));
    return r;
}
inline V V::splitlines() const {
    std::istringstream in(key());
    std::string line;
    V r = seq();
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        r.append(line);
    }
    return r;
}
inline bool V::startswith(V s) const { return key().rfind(s.key(), 0) == 0; }
inline std::string quote(const std::string &s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\')
            out += '\\';
        if (c < 32) {
            const char *hex = "0123456789abcdef";
            out += "\\u00";
            out += hex[c / 16];
            out += hex[c % 16];
        } else
            out += c;
    }
    return out + '"';
}
inline std::string V::json() const {
    if (kind == Nil)
        return "null";
    if (kind == Boolean)
        return n ? "true" : "false";
    if (numeric())
        return std::to_string(n);
    if (kind == Text)
        return quote(data->text);
    if (kind == Map) {
        std::string s = "{";
        for (auto &kv : static_cast<Dictionary &>(*data).fields) {
            if (s.size() > 1)
                s += ",";
            s += quote(kv.first) + ":" + kv.second.json();
        }
        return s + "}";
    }
    std::string s = "[";
    for (auto x : data->seq) {
        if (s.size() > 1)
            s += ",";
        s += x.json();
    }
    return s + "]";
}
inline V operator+(V a, V b) {
    if (a.kind == V::List) {
        V r = a.copy();
        r.extend(b);
        return r;
    }
    return a.number() + b.number();
}
inline V operator-(V a, V b) {
    if (a.kind == V::Set) {
        V r = V::make(V::Set);
        for (auto x : a.data->seq)
            if (!b.has(x))
                r.add(x);
        return r;
    }
    return a.number() - b.number();
}
inline V operator-(V a) { return -a.number(); }
inline V operator*(V a, V b) {
    if (a.kind == V::List) {
        V r = seq();
        for (int i = 0; i < b.number(); i++)
            r.extend(a);
        return r;
    }
    return a.number() * b.number();
}
inline V operator/(V a, V b) { return a.number() / b.number(); }
inline V operator%(V a, V b) { return a.number() % b.number(); }

inline V as_set(V v = seq()) {
    V r = V::make(V::Set);
    for (auto x : v.data->seq)
        r.add(x);
    return r;
}
inline V as_list(V v = seq()) {
    V r = seq();
    r.extend(v);
    return r;
}
inline V range(V a, V b, V step = 1) {
    V r = seq();
    for (int i = a.number(); step.n > 0 ? i < b.number() : i > b.number(); i += step.n)
        r.append(i);
    return r;
}
inline V range(V n) { return range(0, n); }
inline V reversed(V v) {
    V r = as_list(v);
    std::reverse(r.data->seq.begin(), r.data->seq.end());
    return r;
}
inline V sorted(V v, V reverse = false) {
    V r = as_list(v);
    std::stable_sort(r.data->seq.begin(), r.data->seq.end());
    return reverse ? reversed(r) : r;
}
inline V enumerate(V v) {
    V r = seq();
    int i = 0;
    for (auto x : v.data->seq)
        r.append(seq({i++, x}));
    return r;
}
inline V combinations(V v, V count) {
    V r = seq(), current = seq();
    std::function<void(int)> visit = [&](int start) {
        if (current.size() == count.n) {
            r.append(current.copy());
            return;
        }
        for (int i = start; i <= v.size() - count.n + current.size(); i++) {
            current.append(v.at(i));
            visit(i + 1);
            current.pop();
        }
    };
    visit(0);
    return r;
}
inline V product(V a, V b) {
    V r = seq();
    for (auto x : a.data->seq)
        for (auto y : b.data->seq)
            r.append(seq({x, y}));
    return r;
}
inline V sum(V v) {
    int n = 0;
    for (auto x : v.data->seq)
        n += x.number();
    return n;
}
inline V counter(V v) {
    V r = dict();
    for (auto x : v.data->seq)
        r.put(x, r.get(x, 0) + 1);
    return r;
}
inline V maximum(V v, V fallback = V()) {
    return v ? *std::max_element(v.data->seq.begin(), v.data->seq.end()) : fallback;
}
inline V minimum(V v) {
    if (!v)
        throw std::runtime_error("empty minimum");
    return *std::min_element(v.data->seq.begin(), v.data->seq.end());
}
inline V first(V v, V fallback) { return v ? v.at(0) : fallback; }
inline V any(V v) {
    for (auto x : v.data->seq)
        if (x)
            return true;
    return false;
}
inline V length(V v) { return v.size(); }
inline V absolute(V v) { return std::abs(v.number()); }
inline V integer(V v) { return v.number(); }
inline V boolean(V v) { return bool(v); }
inline V hand_card(V c, V boosts = 0) {
    V v = c.kind == V::Card ? c.copy() : record<HandState>(V::Card);
    v.n = c.number();
    v.put("boosts", boosts);
    return v;
}
// Hold the list alive and re-read its length after each trigger. An STL
// iterator would be invalidated when the trigger appends or removes a unit.
struct LiveRange {
    V list;
    struct Cursor {
        V list;
        int pos = 0;
        V operator*() const { return list.data->seq.at(pos); }
        void operator++() { ++pos; }
        bool operator!=(int) const { return pos < int(list.data->seq.size()); }
    };
    Cursor begin() const { return {list}; }
    int end() const { return 0; }
};
inline LiveRange live(V list) {
    if (!list.data)
        throw std::runtime_error("expected collection");
    return {list};
}
} // namespace wb
