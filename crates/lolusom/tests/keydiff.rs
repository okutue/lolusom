//! End-to-end: run the real `lolusom` binary on the sample files and check what it writes.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn sample(name: &str) -> PathBuf {
    // Tests run from the crate folder, so the samples are two levels up.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/data")
        .join(name)
}

/// A fresh output folder per test, so tests running at the same time do not collide.
fn out_dir(test: &str) -> PathBuf {
    std::env::temp_dir().join(format!("lolusom-e2e-{test}-{}", std::process::id()))
}

fn keydiff(source: &str, target: &str, out: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lolusom"))
        .arg("keydiff")
        .arg(sample(source))
        .arg(sample(target))
        .arg("--out")
        .arg(out)
        .args(extra)
        .output()
        .unwrap()
}

fn assert_sample_result(output: &Output, out: &Path) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let read = |name: &str| std::fs::read_to_string(out.join(name)).unwrap();
    assert_eq!(read("only_source.csv"), "customer_id\nC001\nC004\n");
    assert_eq!(read("only_target.csv"), "customer_id\nC006\nC007\n");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let both_line = stdout.lines().find(|line| line.starts_with("both:"));
    assert_eq!(
        both_line.map(|line| line.split_whitespace().collect::<Vec<_>>()),
        Some(vec!["both:", "3"])
    );
}

#[test]
fn csv_against_csv() {
    let out = out_dir("csv");
    let output = keydiff("source.csv", "target.csv", &out, &[]);
    assert_sample_result(&output, &out);
    std::fs::remove_dir_all(&out).unwrap();
}

#[test]
fn csv_against_parquet() {
    let out = out_dir("parquet");
    let output = keydiff("source.csv", "target.parquet", &out, &[]);
    assert_sample_result(&output, &out);
    std::fs::remove_dir_all(&out).unwrap();
}

#[test]
fn missing_column_fails_with_a_message() {
    let out = out_dir("missing");
    let output = keydiff("source.csv", "target.csv", &out, &["--key", "nope"]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(r#"column "nope" is not in the data"#),
        "{stderr}"
    );
}

#[test]
fn unknown_format_fails_with_a_message() {
    let out = out_dir("format");
    let output = keydiff("source.csv", "../../README.md", &out, &[]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("use a .csv or .parquet file"), "{stderr}");
}

#[test]
fn composite_key_per_day() {
    let out = out_dir("by-day");
    let args = [
        "--key",
        "order_id",
        "--key",
        "line_no",
        "--date",
        "order_date",
    ];
    let output = keydiff(
        "order_lines_source.csv",
        "order_lines_target.csv",
        &out,
        &args,
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let read = |name: &str| std::fs::read_to_string(out.join(name)).unwrap();
    assert_eq!(
        read("only_source.csv"),
        "order_id,line_no,order_date\n1002,2,2026-01-05\n1003,1,2026-01-05\n"
    );
    assert_eq!(
        read("only_target.csv"),
        "order_id,line_no,order_date\n1006,1,2026-01-07\n"
    );
    assert_eq!(
        read("by_day.csv"),
        "day,only_source,only_target,both\n\
         2026-01-04,0,0,2\n2026-01-05,2,0,1\n2026-01-06,0,0,1\n2026-01-07,0,1,1\n"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("2 of 4 days have gaps"), "{stdout}");
    assert!(stdout.contains("different day on each side: 1"), "{stdout}");
    std::fs::remove_dir_all(&out).unwrap();
}

#[test]
fn window_needs_a_date_column_and_the_right_order() {
    let out = out_dir("window");
    let fails_with = |args: &[&str], message: &str| {
        let output = keydiff(
            "order_lines_source.csv",
            "order_lines_target.csv",
            &out,
            args,
        );
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(message), "{stderr}");
    };
    fails_with(&["--since", "2026-01-05"], "--date");
    fails_with(
        &[
            "--date",
            "order_date",
            "--since",
            "2026-01-06",
            "--until",
            "2026-01-05",
        ],
        "is after --until",
    );
}

#[test]
fn memory_option_is_accepted() {
    let out = out_dir("memory");
    let output = keydiff("source.csv", "target.csv", &out, &["--memory", "0"]);
    assert_sample_result(&output, &out);
    std::fs::remove_dir_all(&out).unwrap();
}

#[test]
fn a_query_needs_a_connection() {
    let output = Command::new(env!("CARGO_BIN_EXE_lolusom"))
        .args(["profile", "sql:SELECT 1 AS a"])
        .env_remove("LOLUSOM_CONNECTION")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("needs --connection"), "{stderr}");
}

#[test]
fn an_api_file_must_make_sense() {
    let path = std::env::temp_dir().join(format!("lolusom-api-{}.json", std::process::id()));
    let fails_with = |text: &str, message: &str| {
        std::fs::write(&path, text).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_lolusom"))
            .args(["profile", &format!("api:{}", path.display())])
            .env("LOLUSOM_TEST_TOKEN", "secret-token")
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(message), "{stderr}");
        assert!(!stderr.contains("secret-token"), "{stderr}");
    };
    fails_with(r#"{"url": "x", "page": "y"}"#, "unknown field `page`");
    fails_with(
        r#"{"url": "x", "headers": {"A": "${LOLUSOM_NOT_SET}"}}"#,
        "environment variable LOLUSOM_NOT_SET is not set",
    );
    // The variable is found, and the next mistake is the one reported.
    fails_with(
        r#"{"url": "x", "headers": {"A": "Bearer ${LOLUSOM_TEST_TOKEN}"}}"#,
        "url must start with https://",
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn vectors_by_key() {
    let folder = out_dir("vectors");
    std::fs::create_dir_all(&folder).unwrap();
    let source = folder.join("source.csv");
    let target = folder.join("target.csv");
    std::fs::write(&source, "id,v\na,\"[1, 0]\"\nb,\"[1, 0]\"\nc,\"[1, 0]\"\n").unwrap();
    std::fs::write(&target, "id,v\na,\"[2, 0]\"\nb,\"[0, 1]\"\nd,\"[1, 0]\"\n").unwrap();
    let run = |args: &[&std::ffi::OsStr]| {
        let output = Command::new(env!("CARGO_BIN_EXE_lolusom"))
            .args(["vectors", "--vector", "v"])
            .args(args)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        String::from_utf8(output.stdout).unwrap()
    };
    run(&[
        source.as_ref(),
        target.as_ref(),
        "--out".as_ref(),
        folder.as_ref(),
    ]);
    let read = |name: &str| std::fs::read_to_string(folder.join(name)).unwrap();
    assert_eq!(read("only_source.csv"), "id\nc\n");
    assert_eq!(read("only_target.csv"), "id\nd\n");
    assert_eq!(
        read("different.csv"),
        "id,reason,similarity\nb,changed,0.000000\n"
    );

    let described = run(&[source.as_ref()]);
    assert!(described.contains("3 rows"), "{described}");
    std::fs::remove_dir_all(&folder).unwrap();
}

/// Writes two small tables, and compares them with these options.
fn values(test: &str, target: &str, extra: &[&str]) -> (Output, PathBuf) {
    let out = out_dir(test);
    std::fs::create_dir_all(&out).unwrap();
    let source = "id,day,amount\n1,2026-01-01,10.50\n2,2026-01-01,20\n3,2026-01-02,30\n";
    std::fs::write(out.join("source.csv"), source).unwrap();
    std::fs::write(out.join("target.csv"), target).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_lolusom"))
        .arg("keydiff")
        .arg(out.join("source.csv"))
        .arg(out.join("target.csv"))
        .arg("--out")
        .arg(&out)
        .args(extra)
        .output()
        .unwrap();
    (output, out)
}

const CHANGED: &str = "id,day,amount\n1,2026-01-01,10.5\n2,2026-01-01,20.01\n3,2026-01-02,33\n";

#[test]
fn changed_values_are_written_out() {
    let extra = ["--values", "--date", "day", "--tolerance", "amount=0.01"];
    let (output, out) = values("values", CHANGED, &extra);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}");
    let read = |name: &str| std::fs::read_to_string(out.join(name)).unwrap();
    assert_eq!(
        read("changed.csv"),
        "id,day,column,source,target\n3,2026-01-02,amount,30,33\n"
    );
    assert_eq!(
        read("by_day.csv"),
        "day,only_source,only_target,both,changed\n2026-01-01,0,0,2,0\n2026-01-02,0,0,1,1\n"
    );
    assert!(stdout.contains("other amount: 1"), "{stdout}");
    std::fs::remove_dir_all(&out).unwrap();
}

#[test]
fn check_sets_the_exit_code() {
    let code = |test: &str, target: &str, extra: &[&str]| {
        let (output, out) = values(test, target, extra);
        std::fs::remove_dir_all(&out).unwrap();
        output.status.code()
    };
    let same = "amount,id,day\n10.5,1,2026-01-01\n20,2,2026-01-01\n30,3,2026-01-02\n";
    assert_eq!(
        code("same", same, &["--key", "id", "--values", "--check"]),
        Some(0)
    );
    assert_eq!(code("other", CHANGED, &["--values", "--check"]), Some(1));
    // Only the keys were asked for, and those are the same.
    assert_eq!(code("keys", CHANGED, &["--check"]), Some(0));
    assert_eq!(code("unchecked", CHANGED, &["--values"]), Some(0));
    assert_eq!(
        code("error", CHANGED, &["--key", "nope", "--check"]),
        Some(2)
    );
    assert_eq!(code("alone", CHANGED, &["--tolerance", "1"]), Some(2));
}

#[test]
fn a_report_can_be_written() {
    let report = out_dir("report-file").with_extension("html");
    let extra = ["--values", "--report", report.to_str().unwrap()];
    let (output, out) = values("report", CHANGED, &extra);
    assert!(output.status.success());
    let page = std::fs::read_to_string(&report).unwrap();
    assert!(page.contains("2 rows have other values, in amount (2)"));
    std::fs::remove_file(&report).unwrap();
    std::fs::remove_dir_all(&out).unwrap();
}

#[test]
fn secrets_and_commands_are_not_printed() {
    let run = |source: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_lolusom"))
            .args(["profile", source])
            .output()
            .unwrap();
        let text = [output.stdout, output.stderr].concat();
        (output.status.code(), String::from_utf8(text).unwrap())
    };
    let (code, text) = run("http://me:secret@localhost/a.csv?sig=secret");
    assert_eq!(code, Some(2));
    assert!(
        text.contains("http://localhost/a.csv") && !text.contains("secret"),
        "{text}"
    );

    let out = out_dir("commands");
    std::fs::create_dir_all(&out).unwrap();
    let file = out.join("a.csv");
    std::fs::write(&file, "id\u{1b}[2J,x\nA\u{1b}[31m,1\n").unwrap();
    let (code, text) = run(file.to_str().unwrap());
    std::fs::remove_dir_all(&out).unwrap();
    assert_eq!(code, Some(0));
    assert!(
        text.contains("A\\u{1b}[31m") && !text.contains('\u{1b}'),
        "{text}"
    );
}

#[test]
fn a_table_with_a_very_long_cell_is_printed() {
    let out = out_dir("long");
    std::fs::create_dir_all(&out).unwrap();
    let (file, name) = (out.join("long.csv"), "x".repeat(70_000));
    std::fs::write(&file, format!("id,{name}\n1,2\n")).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_lolusom"))
        .arg("profile")
        .arg(&file)
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{error}");
    assert!(String::from_utf8_lossy(&output.stdout).contains(&name));
    std::fs::remove_dir_all(&out).unwrap();
}
