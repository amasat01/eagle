// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/* Three spellings are reserved vocabulary of a lane that is not active yet and must be absent from eagle's sources:
 * the scan walks the source tree (never a fixed file list, so a new directory is covered by itself), reads each source
 * file as plain text and matches case-insensitively. The scan must also be able to fail: it is run over scratch trees
 * with a planted occurrence, and over one whose only occurrence sits in a pruned directory. CUDA-free; compiled by CXX
 * in BOTH build modes. */
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace eagle_tests {
namespace ReservedWordsTest {

namespace fs = std::filesystem;

namespace {

const std::array<std::string, 3> RESERVED = { "AggregateRegion", "aggregate_kernel", "hawk.aggregate" };

// A floor, not an equality: a new file must not break the scan, a walk that resolves to the wrong root must.
constexpr std::size_t MIN_FILES_WALKED = 60;

std::string lowered(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

// Directories that are not source: documentation, tests, build trees, hidden and packaging folders.
bool pruned(const std::string& name)
{
    return name.rfind(".", 0) == 0 || name.rfind("build", 0) == 0 || name == "__pycache__" || name == "docs" ||
           name == "tests" || (name.size() > 9 && name.compare(name.size() - 9, 9, ".egg-info") == 0);
}

bool isSource(const fs::path& p)
{
    static const std::set<std::string> extensions = { ".py", ".h", ".hpp", ".cuh", ".cu", ".cc", ".cpp", ".c" };
    return extensions.count(p.extension().string()) != 0;
}

std::vector<fs::path> sourceFiles(const fs::path& root)
{
    std::vector<fs::path> out;
    for (fs::recursive_directory_iterator it(root), end; it != end; ++it) {
        if (it->is_directory() && pruned(it->path().filename().string())) it.disable_recursion_pending();
        else if (it->is_regular_file() && isSource(it->path())) out.push_back(it->path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

struct Hit { fs::path file; int line; std::string word; };

std::vector<Hit> scan(const fs::path& root)
{
    std::vector<Hit> hits;
    for (const fs::path& file : sourceFiles(root)) {
        std::ifstream in(file);
        std::string text;
        for (int line = 1; std::getline(in, text); ++line)
            for (const std::string& word : RESERVED)
                if (lowered(text).find(lowered(word)) != std::string::npos) hits.push_back({ file, line, word });
    }
    return hits;
}

// The repository root: this file is <root>/tests/test_ReservedWords.cpp.
fs::path repoRoot() { return fs::path(__FILE__).parent_path().parent_path(); }

// A scratch tree under the system temp directory, removed with its owner.
struct Scratch {
    fs::path root;
    Scratch()
    {
        std::string pattern = (fs::temp_directory_path() / "eagle_reserved_XXXXXX").string();
        root = ::mkdtemp(pattern.data());
    }
    ~Scratch() { fs::remove_all(root); }
    void write(const std::string& dir, const std::string& name, const std::string& text) const
    {
        fs::create_directories(root / dir);
        std::ofstream(root / dir / name) << text;
    }
};

}  // namespace

TEST(ReservedWords, TheWalkCoversTheRealTree)
{
    const std::vector<fs::path> files = sourceFiles(repoRoot());
    ASSERT_GE(files.size(), MIN_FILES_WALKED) << "the scan resolved to the wrong root: " << repoRoot();
    std::set<std::string> seen;
    for (const fs::path& f : files) seen.insert(fs::relative(f, repoRoot()).generic_string());
    for (const char* expected : { "eagle/cuda/Graph.h", "plugin/plugin_registry/registry.h", "eagle/door/eg_door.h" })
        EXPECT_EQ(seen.count(expected), 1u) << expected;
}

TEST(ReservedWords, TheThreeReservedSpellingsAreAbsentFromEagleSources)
{
    const std::vector<Hit> hits = scan(repoRoot());
    for (const Hit& h : hits)
        ADD_FAILURE() << fs::relative(h.file, repoRoot()).string() << ":" << h.line << ": reserved word '" << h.word << "'";
}

TEST(ReservedWords, TheScanReportsAPlantedOccurrenceOfEachSpellingAtItsLine)
{
    for (const std::string& word : RESERVED) {
        Scratch tree;
        tree.write("plugin", "injected.h", "// first line\nint " + word + " = 0;\n");
        const std::vector<Hit> hits = scan(tree.root);
        ASSERT_EQ(hits.size(), 1u) << word;
        EXPECT_EQ(hits[0].word, word);
        EXPECT_EQ(hits[0].line, 2);
        EXPECT_EQ(hits[0].file.filename(), "injected.h");
    }
}

TEST(ReservedWords, AnOccurrenceInAPrunedDirectoryIsNotReportedAndOneBesideItIs)
{
    Scratch tree;
    for (const char* dir : { "tests", "docs", "build_cuda", ".cache" }) tree.write(dir, "ignored.h", "class AggregateRegion {};\n");
    tree.write("plugin", "real_source.h", "class AggregateRegion {};\n");
    const std::vector<Hit> hits = scan(tree.root);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits[0].file.filename(), "real_source.h");
}

}  // namespace ReservedWordsTest
}  // namespace eagle_tests
