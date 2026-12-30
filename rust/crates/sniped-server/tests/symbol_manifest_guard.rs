//! Cross-language guard: keeps Rust / Python / frontend symbol manifests aligned.

use std::fs;
use std::path::PathBuf;

use sniped_core::{FeeGroup, MarketCategory, Symbol};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repository root")
        .to_path_buf()
}

fn read_repo_file(relative: &str) -> String {
    let path = repo_root().join(relative);
    fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!("failed to read {}: {error}", path.display());
    })
}

fn matching_delimiter(source: &str, open_index: usize, open: char, close: char) -> usize {
    let mut depth = 0usize;
    for (offset, ch) in source[open_index..].char_indices() {
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return open_index + offset;
            }
        }
    }
    panic!("unbalanced {open}...{close} starting at byte {open_index}");
}

fn extract_quoted_strings(block: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in block.lines() {
        let line = line.split('#').next().unwrap_or("");
        let mut chars = line.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch != '"' && ch != '\'' {
                continue;
            }
            let quote = ch;
            let mut value = String::new();
            while let Some(next) = chars.next() {
                if next == '\\' {
                    if let Some(escaped) = chars.next() {
                        value.push(escaped);
                    }
                } else if next == quote {
                    break;
                } else {
                    value.push(next);
                }
            }
            out.push(value);
        }
    }
    out
}

fn parse_rust_symbol_array(source: &str, marker: &str) -> Vec<String> {
    let start = source
        .find(marker)
        .unwrap_or_else(|| panic!("missing Rust manifest marker `{marker}`"));
    let tail = &source[start..];
    let equals = tail
        .find('=')
        .unwrap_or_else(|| panic!("missing `=` after `{marker}`"));
    let open_rel = tail[equals..]
        .find('[')
        .map(|index| equals + index)
        .unwrap_or_else(|| panic!("missing array for `{marker}`"));
    let close = matching_delimiter(tail, open_rel, '[', ']');
    let block = &tail[open_rel + 1..close];
    let mut variants = Vec::new();
    let mut cursor = block;
    while let Some(index) = cursor.find("Symbol::") {
        cursor = &cursor[index + "Symbol::".len()..];
        let ident_len = cursor
            .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
            .unwrap_or(cursor.len());
        if ident_len > 0 {
            variants.push(cursor[..ident_len].to_string());
        }
    }
    assert!(!variants.is_empty(), "no symbols parsed for `{marker}`");
    variants
}

fn parse_python_tuple(source: &str, marker: &str) -> Vec<String> {
    let start = source
        .find(marker)
        .unwrap_or_else(|| panic!("missing Python manifest marker `{marker}`"));
    let tail = &source[start..];
    let equals = tail
        .find('=')
        .unwrap_or_else(|| panic!("missing `=` after `{marker}`"));
    let open_rel = tail[equals..]
        .find('(')
        .map(|index| equals + index)
        .unwrap_or_else(|| panic!("missing tuple for `{marker}`"));
    let close = matching_delimiter(tail, open_rel, '(', ')');
    let values = extract_quoted_strings(&tail[open_rel + 1..close]);
    assert!(!values.is_empty(), "no symbols parsed for `{marker}`");
    values
}

fn parse_python_frozenset_strings(source: &str, marker: &str) -> Vec<String> {
    let start = source
        .find(marker)
        .unwrap_or_else(|| panic!("missing Python set marker `{marker}`"));
    let tail = &source[start..];
    let open_rel = tail
        .find('{')
        .unwrap_or_else(|| panic!("missing set literal for `{marker}`"));
    let close = matching_delimiter(tail, open_rel, '{', '}');
    extract_quoted_strings(&tail[open_rel + 1..close])
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FrontendMarket {
    symbol: String,
    category: String,
    fee_group: String,
}

fn parse_ts_string_field(object: &str, field: &str) -> String {
    let needle = format!("{field}:");
    let start = object
        .find(&needle)
        .unwrap_or_else(|| panic!("missing field `{field}` in frontend market object: {object}"));
    let tail = &object[start + needle.len()..];
    let quote = tail
        .find(['\'', '"'])
        .unwrap_or_else(|| panic!("missing quoted value for `{field}`: {object}"));
    let quote_char = tail[quote..].chars().next().unwrap();
    let value_tail = &tail[quote + 1..];
    let end = value_tail
        .find(quote_char)
        .unwrap_or_else(|| panic!("unterminated quoted value for `{field}`: {object}"));
    value_tail[..end].to_string()
}

fn parse_frontend_fallback_markets(source: &str) -> Vec<FrontendMarket> {
    let start = source
        .find("const FALLBACK_MARKETS")
        .expect("missing FALLBACK_MARKETS declaration");
    let tail = &source[start..];
    let equals = tail.find('=').expect("missing `=` for FALLBACK_MARKETS");
    let open_rel = tail[equals..]
        .find('[')
        .map(|index| equals + index)
        .expect("missing array literal for FALLBACK_MARKETS");
    let close = matching_delimiter(tail, open_rel, '[', ']');
    let block = &tail[open_rel + 1..close];
    let mut rows = Vec::new();
    let mut rest = block;
    while let Some(open) = rest.find('{') {
        let object_close = matching_delimiter(rest, open, '{', '}');
        let object = &rest[open + 1..object_close];
        rows.push(FrontendMarket {
            symbol: parse_ts_string_field(object, "symbol"),
            category: parse_ts_string_field(object, "category"),
            fee_group: parse_ts_string_field(object, "fee_group"),
        });
        rest = &rest[object_close + 1..];
    }
    assert!(
        !rows.is_empty(),
        "no markets parsed from FALLBACK_MARKETS"
    );
    rows
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FrontendRosterEntry {
    symbol: String,
    fee_group: String,
}

fn parse_frontend_arena_roster(source: &str) -> Vec<FrontendRosterEntry> {
    let start = source
        .find("const ARENA_ROSTER")
        .expect("missing ARENA_ROSTER declaration");
    let tail = &source[start..];
    let equals = tail.find('=').expect("missing `=` for ARENA_ROSTER");
    let open_rel = tail[equals..]
        .find('[')
        .map(|index| equals + index)
        .expect("missing array literal for ARENA_ROSTER");
    let close = matching_delimiter(tail, open_rel, '[', ']');
    let mut rows = Vec::new();
    let mut rest = &tail[open_rel + 1..close];
    while let Some(open) = rest.find('{') {
        let object_close = matching_delimiter(rest, open, '{', '}');
        let object = &rest[open + 1..object_close];
        rows.push(FrontendRosterEntry {
            symbol: parse_ts_string_field(object, "symbol"),
            fee_group: parse_ts_string_field(object, "feeGroup"),
        });
        rest = &rest[object_close + 1..];
    }
    assert!(!rows.is_empty(), "no entries parsed from ARENA_ROSTER");
    rows
}

fn parse_fee_group_fallback_default(source: &str) -> String {
    let start = source
        .find("function resolveFeeGroupFallback")
        .expect("missing resolveFeeGroupFallback function");
    let tail = &source[start..];
    let end = tail
        .find('}')
        .expect("missing closing brace for resolveFeeGroupFallback");
    let body = &tail[..end];
    assert!(
        body.contains("ARENA_ROSTER.find"),
        "resolveFeeGroupFallback must resolve fee groups from ARENA_ROSTER"
    );
    let literals = extract_quoted_strings(body);
    assert_eq!(
        literals.len(),
        1,
        "resolveFeeGroupFallback must expose exactly one literal fallback fee group, found {literals:?}"
    );
    literals[0].clone()
}

fn ordered_diff(actual: &[String], expected: &[String]) -> Vec<String> {
    let mut issues = Vec::new();
    for symbol in expected {
        if !actual.contains(symbol) {
            issues.push(format!("missing `{symbol}`"));
        }
    }
    for symbol in actual {
        if !expected.contains(symbol) {
            issues.push(format!("unexpected `{symbol}`"));
        }
    }
    if issues.is_empty() && actual != expected {
        let first_mismatch = actual
            .iter()
            .zip(expected.iter())
            .position(|(left, right)| left != right)
            .unwrap_or_else(|| actual.len().min(expected.len()));
        issues.push(format!(
            "order mismatch at index {first_mismatch}: actual `{}` vs expected `{}`",
            actual
                .get(first_mismatch)
                .map(String::as_str)
                .unwrap_or("<none>"),
            expected
                .get(first_mismatch)
                .map(String::as_str)
                .unwrap_or("<none>")
        ));
    }
    issues
}

fn assert_ordered_manifest(name: &str, actual: &[String], expected: &[String]) {
    let issues = ordered_diff(actual, expected);
    assert!(
        issues.is_empty(),
        "symbol manifest `{name}` drifted from Rust core.\n  actual:   {actual:?}\n  expected: {expected:?}\n  issues:   {}",
        issues.join("; ")
    );
}

fn symbol_category(symbol: Symbol) -> &'static str {
    match symbol.category() {
        MarketCategory::Crypto => "CRYPTO",
        MarketCategory::Rwa => "RWA",
    }
}

#[test]
fn symbol_manifests_match_across_rust_python_and_frontend() {
    let rust_core_source = read_repo_file("rust/crates/sniped-core/src/lib.rs");
    let rust_all_variants = parse_rust_symbol_array(&rust_core_source, "pub const ALL:");
    let rust_arena_variants = parse_rust_symbol_array(&rust_core_source, "pub const ARENA_MARKETS:");
    let runtime_all_variants: Vec<String> = Symbol::ALL
        .iter()
        .map(|symbol| format!("{symbol:?}"))
        .collect();
    let runtime_arena_variants: Vec<String> = Symbol::ARENA_MARKETS
        .iter()
        .map(|symbol| format!("{symbol:?}"))
        .collect();
    assert_ordered_manifest(
        "rust/crates/sniped-core/src/lib.rs Symbol::ALL (source vs enum)",
        &rust_all_variants,
        &runtime_all_variants,
    );
    assert_ordered_manifest(
        "rust/crates/sniped-core/src/lib.rs Symbol::ARENA_MARKETS (source vs enum)",
        &rust_arena_variants,
        &runtime_arena_variants,
    );
    assert_ordered_manifest(
        "rust/crates/sniped-core/src/lib.rs Symbol::ALL vs Symbol::ARENA_MARKETS",
        &runtime_all_variants,
        &runtime_arena_variants,
    );

    let canonical: Vec<String> = Symbol::ARENA_MARKETS
        .iter()
        .map(|symbol| symbol.as_str().to_string())
        .collect();
    assert!(
        !canonical.is_empty(),
        "Rust canonical symbol manifest must not be empty"
    );
    assert_eq!(
        canonical.first().map(String::as_str),
        Some("BTC-USDT"),
        "BTC-USDT must remain the first arena symbol"
    );
    let first_symbol = Symbol::parse_symbol(&canonical[0]).expect("parse BTC-USDT");
    assert_eq!(
        symbol_category(first_symbol),
        "CRYPTO",
        "BTC-USDT must be the first CRYPTO symbol"
    );

    let bitget_source =
        read_repo_file("packages/market-provider/src/deep_liquidity_market/bitget_ws.py");
    let bitget_symbols = parse_python_tuple(&bitget_source, "DEFAULT_BITGET_SYMBOLS");
    assert_ordered_manifest(
        "packages/market-provider/src/deep_liquidity_market/bitget_ws.py DEFAULT_BITGET_SYMBOLS",
        &bitget_symbols,
        &canonical,
    );

    let arena_api_source =
        read_repo_file("services/game-service/src/deep_liquidity_game_service/api/arena.py");
    let python_arena_symbols =
        parse_python_tuple(&arena_api_source, "SUPPORTED_ARENA_MARKETS");
    assert_ordered_manifest(
        "services/game-service/src/deep_liquidity_game_service/api/arena.py SUPPORTED_ARENA_MARKETS",
        &python_arena_symbols,
        &canonical,
    );

    let arena_service_source =
        read_repo_file("services/game-service/src/deep_liquidity_game_service/services/arena.py");
    let python_group_a =
        parse_python_frozenset_strings(&arena_service_source, "GROUP_A_SYMBOLS");
    let python_group_c =
        parse_python_frozenset_strings(&arena_service_source, "GROUP_C_SYMBOLS");
    for symbol_text in &python_arena_symbols {
        let symbol =
            Symbol::parse_symbol(symbol_text).unwrap_or_else(|_| panic!("unknown symbol `{symbol_text}`"));
        let (python_fee_group, python_category) = if python_group_a.contains(symbol_text) {
            ("A", "CRYPTO")
        } else if python_group_c.contains(symbol_text) {
            ("C", "RWA")
        } else {
            ("B", "CRYPTO")
        };
        assert_eq!(
            python_fee_group,
            symbol.fee_group().as_str(),
            "Python fee_group mismatch for {symbol_text}"
        );
        assert_eq!(
            python_category,
            symbol_category(symbol),
            "Python category mismatch for {symbol_text}"
        );
    }

    let frontend_source = read_repo_file("apps/game/src/arena/PerpetualArena.tsx");
    let fallback_markets = parse_frontend_fallback_markets(&frontend_source);
    let frontend_symbols: Vec<String> = fallback_markets
        .iter()
        .map(|market| market.symbol.clone())
        .collect();
    assert_ordered_manifest(
        "apps/game/src/arena/PerpetualArena.tsx FALLBACK_MARKETS",
        &frontend_symbols,
        &canonical,
    );
    for market in &fallback_markets {
        let symbol = Symbol::parse_symbol(&market.symbol)
            .unwrap_or_else(|_| panic!("unknown frontend symbol `{}`", market.symbol));
        assert_eq!(
            market.fee_group,
            symbol.fee_group().as_str(),
            "FALLBACK_MARKETS fee_group mismatch for {}: actual `{}`, expected `{}`",
            market.symbol,
            market.fee_group,
            symbol.fee_group().as_str()
        );
        assert_eq!(
            market.category,
            symbol_category(symbol),
            "FALLBACK_MARKETS category mismatch for {}: actual `{}`, expected `{}`",
            market.symbol,
            market.category,
            symbol_category(symbol)
        );
    }
    assert_eq!(
        fallback_markets
            .first()
            .map(|market| (market.symbol.as_str(), market.category.as_str())),
        Some(("BTC-USDT", "CRYPTO")),
        "FALLBACK_MARKETS must place BTC-USDT first as CRYPTO"
    );

    let scoreboard_source = read_repo_file("apps/game/src/arena/ScoreboardView.tsx");
    let arena_roster = parse_frontend_arena_roster(&scoreboard_source);
    let roster_symbols: Vec<String> = arena_roster
        .iter()
        .map(|entry| entry.symbol.clone())
        .collect();
    assert_ordered_manifest(
        "apps/game/src/arena/ScoreboardView.tsx ARENA_ROSTER",
        &roster_symbols,
        &canonical,
    );
    for entry in &arena_roster {
        let symbol = Symbol::parse_symbol(&entry.symbol)
            .unwrap_or_else(|_| panic!("unknown scoreboard roster symbol `{}`", entry.symbol));
        assert_eq!(
            entry.fee_group,
            symbol.fee_group().as_str(),
            "ARENA_ROSTER feeGroup mismatch for {}: actual `{}`, expected `{}`",
            entry.symbol,
            entry.fee_group,
            symbol.fee_group().as_str()
        );
    }
    let fallback_fee_group = parse_fee_group_fallback_default(&scoreboard_source);
    assert_eq!(
        fallback_fee_group,
        FeeGroup::B.as_str(),
        "resolveFeeGroupFallback must fall back to Rust FeeGroup::B for unknown symbols"
    );
    assert!(
        arena_roster
            .iter()
            .any(|entry| entry.fee_group == fallback_fee_group),
        "resolveFeeGroupFallback default `{fallback_fee_group}` must exist in ARENA_ROSTER"
    );
}
