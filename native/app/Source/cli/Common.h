#pragma once

#include "../AudioExport.h"
#include "../BundledContent.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <cmath>
#include <iostream>
#include <map>
#include <set>

namespace cli
{
using namespace juce;
using namespace aims;

struct Failure
{
    int code;
    String message;
};

inline void require(bool ok, const String& message, int code = 4)
{
    if (!ok)
        throw Failure{code, message};
}

inline void check(Result result, int code)
{
    require(result.wasOk(), result.getErrorMessage(), code);
}

inline var obj(std::initializer_list<std::pair<Identifier, var>> entries = {})
{
    var result(new DynamicObject());
    for (auto& [key, value] : entries)
        result.getDynamicObject()->setProperty(key, value);
    return result;
}

inline void put(var& result, Identifier key, const var& value)
{
    result.getDynamicObject()->setProperty(key, value);
}

inline File path(String name)
{
    return File::getCurrentWorkingDirectory().getChildFile(name);
}

inline String str(const var& v, String field)
{
    require(v.isString() && v.toString().trim().isNotEmpty(), field + " must be a nonempty string");
    return v.toString();
}

// Dense automation is validated for every mix check. Only allocate and
// format diagnostics if a value fails validation.
inline double number(const var& v, StringRef field, double lo, double hi)
{
    if (v.isInt() || v.isInt64() || v.isDouble())
    {
        const double n = (double)v;
        if (n >= lo && n <= hi)
            return n;
    }
    throw Failure{4, String(field) + " must be a number in [" + String(lo) + ", " + String(hi) + "]"};
}

inline int integer(const var& v, StringRef field, int lo = 0, int hi = 100000000)
{
    const double n = number(v, field, lo, hi);
    if (std::floor(n) != n)
        throw Failure{4, String(field) + " must be an integer"};
    return (int)n;
}

inline bool flag(const var& v, String field)
{
    require(v.isBool(), field + " must be true or false");
    return (bool)v;
}

inline const Array<var>& list(const var& v, String field)
{
    require(v.isArray(), field + " must be an array");
    return *v.getArray();
}

inline const NamedValueSet& fields(const var& v, String field)
{
    require(v.getDynamicObject() != nullptr, field + " must be an object");
    return v.getDynamicObject()->getProperties();
}

inline void keys(const var& v, String allowed)
{
    const auto names = StringArray::fromTokens("op " + allowed, " ", "");
    for (auto& item : fields(v, "operation"))
        require(names.contains(item.name.toString()),
                "Unknown field " + item.name.toString() + " for " + v["op"].toString());
}

inline var parse(String text)
{
    // JUCE parses a single prefix. A wrapper catches trailing tokens on the document.
    var wrapper;
    check(JSON::parse("[" + text.trimCharactersAtStart(String::charToString(0xfeff)) + "]", wrapper), 4);
    require(wrapper.size() == 1, "Expected one JSON document");
    return wrapper[0];
}

inline var readJson(File file)
{
    require(file.existsAsFile() && file.hasReadAccess(), "Cannot read " + file.getFullPathName(), 3);
    return parse(file.loadFileAsString());
}

struct Args
{
    StringArray rest;
    String command;
    bool json = false, help = false;
    explicit Args(StringArray argv) : rest(argv)
    {
        json = take("--json");
        help = take("--help") || take("-h");
        command = rest.isEmpty() ? "help" : rest[0];
        rest.remove(0);
    }
    bool take(String key)
    {
        int i = rest.indexOf(key);
        if (i < 0)
            return false;
        rest.remove(i);
        return true;
    }
    String option(String key, String fallback = {})
    {
        int i = rest.indexOf(key);
        if (i < 0)
            return fallback;
        require(rest[i + 1].isNotEmpty() && !rest[i + 1].startsWith("--"), "Missing value for " + key, 2);
        String value = rest[i + 1];
        rest.removeRange(i, 2);
        return value;
    }
    int index(String key, int fallback)
    {
        auto value = option(key);
        if (value.isEmpty())
            return fallback;
        require(value.length() <= 9 && value.containsOnly("0123456789"), key + " needs a nonnegative integer", 2);
        return value.getIntValue();
    }
    String finish(bool positional = false)
    {
        if (positional)
            require(!rest.isEmpty() && !rest[0].startsWith("--"), "Missing argument for " + command + " (see --help)",
                    2);
        require(rest.size() == (int)positional, "Unexpected argument " + rest[(int)positional] + " (see --help)", 2);
        return rest[0];
    }
};

inline var page(int start, int limit, const Array<var>& items)
{
    require(limit > 0, "--limit must be positive", 2);
    Array<var> rows;
    for (int i = start; i < items.size() && rows.size() < limit; ++i)
        rows.add(items[i]);
    int next = start + rows.size();
    return obj({{"items", rows},
                {"total", items.size()},
                {"offset", start},
                {"next_offset", next < items.size() ? var(next) : var()}});
}
} // namespace cli
