//! Rust-owned author-v3 observation preparation.
//! Reads only v3 interval/reference assets; Python is not an input.
use anyhow::{Context, Result};
use arrow::array::{
    Array, ArrayRef, BooleanArray, Date32Array, Float64Array, Int16Array, Int64Array, StringArray,
};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use clap::Parser;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    artifact_root: PathBuf,
    #[arg(long)]
    output_root: PathBuf,
    #[arg(long)]
    pool: String,
    #[arg(long)]
    horizon: usize,
    #[arg(long, default_value = "har")]
    model: String,
    #[arg(long, default_value_t = 1e-16)]
    epsilon: f64,
    /// Exact fixed-universe members.parquet; required with --pool fixed.
    #[arg(long)]
    fixed_universe: Option<PathBuf>,
    /// Bounded validation only. A formal fixed-universe run must omit this.
    #[arg(long)]
    max_stocks: Option<usize>,
}
#[derive(Clone)]
struct Member {
    from: i32,
    to: Option<i32>,
    index: String,
}
#[derive(Clone)]
struct Raw {
    day: i32,
    slot: usize,
    rv: f64,
    ret: f64,
    ok: bool,
}
fn f(b: &RecordBatch, n: &str) -> Result<Float64Array> {
    let x = cast(
        b.column_by_name(n).context(n.to_owned())?,
        &DataType::Float64,
    )?;
    Ok(x.as_any()
        .downcast_ref::<Float64Array>()
        .context(n.to_owned())?
        .clone())
}
fn i16a(b: &RecordBatch, n: &str) -> Result<Int16Array> {
    let x = cast(b.column_by_name(n).context(n.to_owned())?, &DataType::Int16)?;
    Ok(x.as_any()
        .downcast_ref::<Int16Array>()
        .context(n.to_owned())?
        .clone())
}
fn boola(b: &RecordBatch, n: &str) -> Result<BooleanArray> {
    b.column_by_name(n)
        .context(n.to_owned())?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .context(n.to_owned())
        .cloned()
}
fn datea(b: &RecordBatch, n: &str) -> Result<Date32Array> {
    b.column_by_name(n)
        .context(n.to_owned())?
        .as_any()
        .downcast_ref::<Date32Array>()
        .context(n.to_owned())
        .cloned()
}
fn s(b: &RecordBatch, n: &str) -> Result<StringArray> {
    let x = cast(b.column_by_name(n).context(n.to_owned())?, &DataType::Utf8)?;
    Ok(x.as_any()
        .downcast_ref::<StringArray>()
        .context(n.to_owned())?
        .clone())
}
fn bins(h: usize) -> Result<usize> {
    Ok(match h {
        10 => 24,
        30 => 8,
        60 => 4,
        _ => anyhow::bail!("horizon must be 10, 30 or 60"),
    })
}
fn q(mut x: Vec<f64>, p: f64) -> Option<f64> {
    x.retain(|v| v.is_finite());
    if x.is_empty() {
        return None;
    };
    x.sort_by(|a, b| a.total_cmp(b));
    let z = (x.len() - 1) as f64 * p;
    let lo = z.floor() as usize;
    let hi = z.ceil() as usize;
    Some(x[lo] + (x[hi] - x[lo]) * (z - lo as f64))
}
fn transform(mut x: Vec<f64>, clip: bool) -> Vec<f64> {
    let mut last = f64::NAN;
    for v in x.iter_mut() {
        if v.is_finite() {
            last = *v
        } else if last.is_finite() {
            *v = last
        }
    }
    if clip {
        let lo = q(x.clone(), 0.001);
        let hi = q(x.clone(), 0.999);
        if let (Some(lo), Some(hi)) = (lo, hi) {
            for v in x.iter_mut() {
                if v.is_finite() {
                    *v = v.clamp(lo, hi)
                }
            }
        }
    }
    x
}
fn read_calendar(root: &Path) -> Result<Vec<i32>> {
    let rd = ParquetRecordBatchReaderBuilder::try_new(File::open(
        root.join("reference/trading_calendar.parquet"),
    )?)?
    .build()?;
    let mut out = vec![];
    for b in rd {
        let b = b?;
        let d = datea(&b, "trade_date")?;
        let ok = boola(&b, "is_observed_market_day")?;
        for i in 0..b.num_rows() {
            if ok.value(i) {
                out.push(d.value(i))
            }
        }
    }
    out.sort();
    Ok(out)
}
fn members(root: &Path) -> Result<HashMap<String, Vec<Member>>> {
    let rd = ParquetRecordBatchReaderBuilder::try_new(File::open(
        root.join("reference/membership_intervals.parquet"),
    )?)?
    .build()?;
    let mut out = HashMap::new();
    for b in rd {
        let b = b?;
        let c = s(&b, "ts_code")?;
        let ix = s(&b, "index_code")?;
        let f = datea(&b, "effective_from")?;
        let t = datea(&b, "effective_to")?;
        for i in 0..b.num_rows() {
            out.entry(c.value(i).to_owned())
                .or_insert_with(Vec::new)
                .push(Member {
                    from: f.value(i),
                    to: if t.is_null(i) { None } else { Some(t.value(i)) },
                    index: ix.value(i).to_owned(),
                });
        }
    }
    Ok(out)
}
fn liquid(root: &Path) -> Result<HashMap<i32, HashSet<String>>> {
    let p = root.join("reference/liquid100_monthly.parquet");
    if !p.exists() {
        return Ok(HashMap::new());
    };
    let rd = ParquetRecordBatchReaderBuilder::try_new(File::open(p)?)?.build()?;
    let mut out = HashMap::new();
    for b in rd {
        let b = b?;
        let m = datea(&b, "month")?;
        let c = s(&b, "ts_code")?;
        for i in 0..b.num_rows() {
            out.entry(m.value(i))
                .or_insert_with(HashSet::new)
                .insert(c.value(i).to_owned());
        }
    }
    Ok(out)
}
fn fixed_members(path: &Path) -> Result<HashSet<String>> {
    let rd = ParquetRecordBatchReaderBuilder::try_new(
        File::open(path).with_context(|| format!("fixed universe {}", path.display()))?,
    )?
    .build()?;
    let mut out = HashSet::new();
    for b in rd {
        let b = b?;
        let c = s(&b, "ts_code")?;
        for i in 0..b.num_rows() {
            if !c.is_null(i) {
                out.insert(c.value(i).to_owned());
            }
        }
    }
    if out.is_empty() {
        anyhow::bail!("fixed universe contains no ts_code")
    };
    Ok(out)
}
fn month(day: i32) -> i32 {
    use chrono::{Datelike, Duration, NaiveDate};
    let e = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
    let d = e + Duration::days(day as i64);
    (NaiveDate::from_ymd_opt(d.year(), d.month(), 1).unwrap() - e).num_days() as i32
}
fn eligible(
    code: &str,
    day: i32,
    pool: &str,
    mem: &HashMap<String, Vec<Member>>,
    liq: &HashMap<i32, HashSet<String>>,
) -> bool {
    if pool == "liquid100" {
        return liq.get(&month(day)).is_some_and(|x| x.contains(code));
    }
    let want = if pool == "csi300" {
        "000300.SH"
    } else if pool == "csi500" {
        "000905.SH"
    } else {
        ""
    };
    mem.get(code).is_some_and(|xs| {
        xs.iter().any(|x| {
            x.from <= day
                && x.to.map(|z| day < z).unwrap_or(true)
                && (pool == "union" || x.index == want)
        })
    })
}
fn files(p: &Path) -> Result<Vec<PathBuf>> {
    let mut x = fs::read_dir(p)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|z| z == "parquet"))
        .collect::<Vec<_>>();
    x.sort();
    Ok(x)
}
fn raw(dir: &Path, h: usize, days: &HashMap<i32, usize>, n: usize) -> Result<Vec<Raw>> {
    let mut out = HashMap::new();
    for p in files(dir)? {
        let rd = ParquetRecordBatchReaderBuilder::try_new(File::open(p)?)?.build()?;
        for b in rd {
            let b = b?;
            let d = datea(&b, "trade_date")?;
            let se = s(&b, "session")?;
            let bl = i16a(&b, "time_block")?;
            let hh = i16a(&b, "horizon_minutes")?;
            let rv = f(&b, "rv_1m")?;
            let r = f(&b, "return")?;
            let ok = boola(&b, "structural_complete")?;
            for i in 0..b.num_rows() {
                if hh.value(i) as usize != h {
                    continue;
                }
                let day = d.value(i);
                let Some(&di) = days.get(&day) else { continue };
                let slot = if se.value(i) == "AM" {
                    bl.value(i) as usize
                } else {
                    n / 2 + bl.value(i) as usize
                };
                out.insert(
                    di * n + slot,
                    Raw {
                        day,
                        slot,
                        rv: rv.value(i),
                        ret: r.value(i),
                        ok: ok.value(i),
                    },
                );
            }
        }
    }
    Ok(out.into_values().collect())
}
fn observation_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("trade_date", DataType::Date32, false),
        Field::new("slot", DataType::Int64, false),
        Field::new("session", DataType::Utf8, false),
        Field::new("time_block", DataType::Int16, false),
        Field::new("ts_code", DataType::Utf8, false),
        Field::new("log_rv", DataType::Float64, true),
        Field::new("return", DataType::Float64, true),
        Field::new("is_member", DataType::Boolean, false),
        Field::new("is_observed", DataType::Boolean, false),
        Field::new("rv_zero_before_clip", DataType::Boolean, false),
    ]))
}
fn market_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("trade_date", DataType::Date32, false),
        Field::new("slot", DataType::Int64, false),
        Field::new("session", DataType::Utf8, false),
        Field::new("time_block", DataType::Int16, false),
        Field::new("market_log_rv", DataType::Float64, true),
    ]))
}
fn write(
    path: &Path,
    code: &str,
    days: &[i32],
    n: usize,
    own: &[f64],
    ret: &[f64],
    member: &[bool],
    obs: &[bool],
    zero: &[bool],
) -> Result<()> {
    let mut d = vec![];
    let mut sl = vec![];
    let mut se = vec![];
    let mut bl = vec![];
    let mut c = vec![];
    for day in days {
        for j in 0..n {
            d.push(*day);
            sl.push(j as i64);
            se.push(if j < n / 2 { "AM" } else { "PM" });
            bl.push((j % (n / 2)) as i16);
            c.push(code);
        }
    }
    let batch = RecordBatch::try_new(
        observation_schema(),
        vec![
            Arc::new(Date32Array::from(d)) as ArrayRef,
            Arc::new(Int64Array::from(sl)),
            Arc::new(StringArray::from(se)),
            Arc::new(Int16Array::from(bl)),
            Arc::new(StringArray::from(c)),
            Arc::new(Float64Array::from(own.to_vec())),
            Arc::new(Float64Array::from(ret.to_vec())),
            Arc::new(BooleanArray::from(member.to_vec())),
            Arc::new(BooleanArray::from(obs.to_vec())),
            Arc::new(BooleanArray::from(zero.to_vec())),
        ],
    )?;
    fs::create_dir_all(path.parent().context("parent")?)?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let mut w = ArrowWriter::try_new(File::create(path)?, batch.schema(), Some(props))?;
    w.write(&batch)?;
    w.close()?;
    Ok(())
}
fn write_market(path: &Path, days: &[i32], n: usize, market: &[f64]) -> Result<()> {
    let mut d = vec![];
    let mut sl = vec![];
    let mut se = vec![];
    let mut bl = vec![];
    for day in days {
        for j in 0..n {
            d.push(*day);
            sl.push(j as i64);
            se.push(if j < n / 2 { "AM" } else { "PM" });
            bl.push((j % (n / 2)) as i16);
        }
    }
    let batch = RecordBatch::try_new(
        market_schema(),
        vec![
            Arc::new(Date32Array::from(d)) as ArrayRef,
            Arc::new(Int64Array::from(sl)),
            Arc::new(StringArray::from(se)),
            Arc::new(Int16Array::from(bl)),
            Arc::new(Float64Array::from(market.to_vec())),
        ],
    )?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let mut w = ArrowWriter::try_new(File::create(path)?, batch.schema(), Some(props))?;
    w.write(&batch)?;
    w.close()?;
    Ok(())
}
fn main() -> Result<()> {
    let a = Args::parse();
    let n = bins(a.horizon)?;
    if !["har", "ols", "lasso", "mlp", "xgboost"].contains(&a.model.as_str()) {
        anyhow::bail!("author producer supports har/ols/lasso/mlp/xgboost")
    };
    let fixed = match (a.pool.as_str(), &a.fixed_universe) {
        ("fixed", None) => anyhow::bail!("--pool fixed requires --fixed-universe"),
        ("fixed", Some(path)) => Some(fixed_members(path)?),
        (_, Some(_)) => anyhow::bail!("--fixed-universe requires --pool fixed"),
        (_, None) => None,
    };
    if a.output_root.exists() {
        anyhow::bail!(
            "refuse to overwrite existing observation root {}",
            a.output_root.display()
        )
    };
    let days = read_calendar(&a.artifact_root)?;
    let daymap = days
        .iter()
        .enumerate()
        .map(|(i, d)| (*d, i))
        .collect::<HashMap<_, _>>();
    let mem = members(&a.artifact_root)?;
    let liq = liquid(&a.artifact_root)?;
    let mut dirs = fs::read_dir(a.artifact_root.join("intervals_by_stock"))?
        .filter_map(|x| x.ok())
        .map(|x| x.path())
        .filter(|x| x.is_dir())
        .filter_map(|p| {
            let code = p
                .file_name()
                .and_then(|x| x.to_str())
                .and_then(|x| x.strip_prefix("ts_code="))
                .map(str::to_owned);
            code.map(|code| (code, p))
        })
        .collect::<Vec<_>>();
    dirs.sort_by(|a, b| a.0.cmp(&b.0));
    if let Some(want) = &fixed {
        let found = dirs.iter().map(|x| x.0.clone()).collect::<HashSet<_>>();
        let missing = want.difference(&found).collect::<Vec<_>>();
        if !missing.is_empty() {
            anyhow::bail!(
                "fixed universe is missing {} stock shards, e.g. {}",
                missing.len(),
                missing[0]
            )
        };
        dirs.retain(|x| want.contains(&x.0));
        if dirs.len() != want.len() {
            anyhow::bail!("fixed universe directory inventory mismatch")
        }
    }
    if let Some(limit) = a.max_stocks {
        if limit == 0 {
            anyhow::bail!("--max-stocks must be positive")
        }
        dirs.truncate(limit);
    }
    let size = days.len() * n;
    let mut sum = vec![0.; size];
    let mut count = vec![0usize; size];
    for (code, dir) in &dirs {
        let mut rv = vec![f64::NAN; size];
        let mut re = vec![f64::NAN; size];
        let mut ob = vec![false; size];
        for x in raw(dir, a.horizon, &daymap, n)? {
            let k = daymap[&x.day] * n + x.slot;
            if x.ok {
                rv[k] = x.rv;
                re[k] = x.ret;
                ob[k] = true
            }
        }
        // Flag the author-forward-filled level BEFORE clipping can lift zeros.
        let rv = transform(rv, false);
        let zero: Vec<bool> = rv.iter().map(|x| *x == 0.0).collect();
        let rv = transform(rv, true);
        let re = transform(re, true);
        let own = rv
            .iter()
            .map(|x| {
                if x.is_finite() {
                    (x + a.epsilon).ln()
                } else {
                    f64::NAN
                }
            })
            .collect::<Vec<_>>();
        let me = (0..size)
            .map(|k| {
                fixed.as_ref().is_some_and(|x| x.contains(code))
                    || eligible(code, days[k / n], &a.pool, &mem, &liq)
            })
            .collect::<Vec<_>>();
        for k in 0..size {
            if me[k] && own[k].is_finite() {
                sum[k] += own[k];
                count[k] += 1
            }
        }
        write(
            &a.output_root
                .join(format!("stock={code}"))
                .join("observations.parquet"),
            code,
            &days,
            n,
            &own,
            &re,
            &me,
            &ob,
            &zero,
        )?;
    }
    let market = (0..size)
        .map(|k| {
            if count[k] > 0 {
                sum[k] / count[k] as f64
            } else {
                f64::NAN
            }
        })
        .collect::<Vec<_>>();
    write_market(
        &a.output_root.join("market_observations.parquet"),
        &days,
        n,
        &market,
    )?;
    println!(
        "{{\"stocks\":{},\"grid_rows_per_stock\":{},\"market_rows\":{}}}",
        dirs.len(),
        size,
        size
    );
    Ok(())
}
