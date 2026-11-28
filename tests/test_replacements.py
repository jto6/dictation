import os

import pytest

from conftest import ROOT, dd


def apply(text, rules):
    return dd.apply_replacements(text, dd.compile_replacements(rules))


class TestParse:
    def test_basic_and_order(self):
        rules = dd.parse_replacements("slash commit => /commit\n\"slash \" => /\n")
        assert rules == [("slash commit", "/commit"), ("slash ", "/")]

    def test_comments_and_blank_lines(self):
        assert dd.parse_replacements("# comment\n\n   # indented\njason => JSON\n") == [("jason", "JSON")]

    def test_hash_inside_rule_is_literal(self):
        assert dd.parse_replacements("c sharp => C#\n") == [("c sharp", "C#")]

    def test_quotes_preserve_edge_spaces(self):
        assert dd.parse_replacements('" - - " => " --"') == [(" - - ", " --")]

    def test_only_first_arrow_splits(self):
        assert dd.parse_replacements("arrow => =>") == [("arrow", "=>")]

    def test_missing_arrow_names_line(self):
        with pytest.raises(ValueError, match="line 2"):
            dd.parse_replacements("a => b\nno arrow here\n")

    def test_empty_key_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            dd.parse_replacements(" => b")

    def test_repo_file_parses(self):
        rules = dd.parse_replacements((ROOT / "replacements.txt").read_text())
        assert ("get commit", "git commit") in rules
        keys = [k for k, _ in rules]
        # specific slash rules must precede the generic fallback
        assert keys.index("slash commit") < keys.index("slash ")


class TestApply:
    def test_word_edges_block_fragments(self):
        assert apply("jason jasonville", [("jason", "JSON")]) == "JSON jasonville"

    def test_case_insensitive(self):
        assert apply("Get Commit", [("get commit", "git commit")]) == "git commit"

    def test_punctuation_edge(self):
        rules = [("D.O.S.", "DOS")]
        assert apply("old D.O.S. box", rules) == "old DOS box"
        assert apply("xD.O.S.", rules) == "xD.O.S."

    def test_whitespace_edge_consumes_space(self):
        rules = [("slash commit", "/commit"), ("slash ", "/")]
        assert apply("slash commit then slash help", rules) == "/commit then /help"

    def test_replacement_is_literal(self):
        assert apply("path", [("path", r"C:\new\1")]) == r"C:\new\1"

    def test_repo_rules_end_to_end(self):
        text = "get commit - -message and cloud code pie test"
        assert dd.apply_replacements(text) == "git commit --message and Claude Code pytest"


class TestHotReload:
    def test_reload_on_change(self, tmp_path):
        f = tmp_path / "r.txt"
        f.write_text("foo => bar\n")
        rules = dd.ReplacementRules(f)
        assert dd.apply_replacements("foo", rules.get()) == "bar"
        f.write_text("foo => baz\n")
        os.utime(f, ns=(1, 10**18))  # force an mtime change regardless of fs resolution
        assert dd.apply_replacements("foo", rules.get()) == "baz"

    def test_bad_edit_keeps_previous_rules(self, tmp_path):
        f = tmp_path / "r.txt"
        f.write_text("foo => bar\n")
        rules = dd.ReplacementRules(f)
        rules.get()
        f.write_text("foo => bar\nbroken line\n")
        os.utime(f, ns=(1, 10**18))
        assert dd.apply_replacements("foo", rules.get()) == "bar"

    def test_missing_file_is_empty_not_fatal(self, tmp_path):
        rules = dd.ReplacementRules(tmp_path / "absent.txt")
        assert rules.get() == []
