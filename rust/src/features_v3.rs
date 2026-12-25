//! Author-script-compatible feature materialisation for one prepared stock.
//!
//! This is deliberately a narrow parity producer: input values are the
//! existing Python v3 preparation fixture, so its output can be compared bit
//! for bit before the equivalent all-Rust observation producer replaces that
//! fixture in production.
use anyhow::{Context, Result};
// Eligibility never changes the observation clock or the feature values.
mod sample_policy;
use arrow::array::{
    Array, ArrayRef, BooleanArray, Date32Array, Float64Array, Int16Array, StringArray,
};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use clap::Parser;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use std::fs::{self, File};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    horizon: usize,
    #[arg(long)]
    model: String,
    #[arg(long, default_value = "universal")]
    scheme: String,
    /// Canonical fixed-universe market series. Dynamic diagnostic inputs may
    /// omit this and retain their legacy embedded market column.
    #[arg(long)]
    market_input: Option<PathBuf>,
    /// Explicit time-major channels; legacy scheme defaults remain unchanged.
    #[arg(long, value_delimiter = ',')]
    channels: Vec<String>,
    #[arg(long)]
    industry_input: Option<PathBuf>,
    #[arg(long)]
    cluster_input: Option<PathBuf>,
    #[arg(long)]
    random_group_input: Option<PathBuf>,
    #[arg(long, default_value = "retain", value_parser = ["retain", "origin-only", "origin-and-target"])]
    zero_policy: String,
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
fn i64a(b: &RecordBatch, n: &str) -> Result<arrow::array::Int64Array> {
    let x = cast(b.column_by_name(n).context(n.to_owned())?, &DataType::Int64)?;
    Ok(x.as_any()
        .downcast_ref::<arrow::array::Int64Array>()
        .context(n.to_owned())?
        .clone())
}
fn windows(h: usize) -> Result<Vec<usize>> {
    Ok(match h {
        10 => vec![3, 6, 12, 24, 120, 480],
        30 => vec![2, 4, 8, 40, 160],
        60 => vec![2, 4, 20, 80],
        240 => vec![2, 5, 10, 20],
        _ => anyhow::bail!("horizon must be 10,30,60,240"),
    })
}
fn bins(h: usize) -> Result<usize> {
    Ok(match h {
        10 => 24,
        30 => 8,
        60 => 4,
        240 => 1,
        _ => anyhow::bail!("bad horizon"),
    })
}
fn mean(a: &[f64]) -> f64 {
    if a.iter().all(|x| x.is_finite()) {
        a.iter().sum::<f64>() / a.len() as f64
    } else {
        f64::NAN
    }
}

fn main() -> Result<()> {
    let a = Args::parse();
    if !["ols", "lasso", "har", "mlp", "xgboost"].contains(&a.model.as_str()) {
        anyhow::bail!("v3 parity producer supports ols, lasso, har, mlp, xgboost")
    };
    if !["single", "universal", "augmented"].contains(&a.scheme.as_str()) {
        anyhow::bail!("bad scheme")
    };
    if a.model == "lasso" && a.scheme == "augmented" {
        anyhow::bail!("author LASSO has no augmented market input")
    }
    let rd = ParquetRecordBatchReaderBuilder::try_new(File::open(&a.input)?)?.build()?;
    let mut day = vec![];
    let mut slot = vec![];
    let mut code = vec![];
    let mut session = vec![];
    let mut block = vec![];
    let mut member = vec![];
    let mut observed = vec![];
    let mut own = vec![];
    let mut market = vec![];
    let mut ret = vec![];
    let mut zero = vec![];
    for b in rd {
        let b = b?;
        let d = datea(&b, "trade_date")?;
        let sl = i64a(&b, "slot")?;
        let c = s(&b, "ts_code")?;
        let se = s(&b, "session")?;
        let bl = i16a(&b, "time_block")?;
        let me = boola(&b, "is_member")?;
        let ob = boola(&b, "is_observed")?;
        let o = f(&b, "log_rv")?;
        let m = b
            .column_by_name("market_log_rv")
            .map(|_| f(&b, "market_log_rv"))
            .transpose()?;
        let r = f(&b, "return")?;
        let z = if a.zero_policy != "retain" {
            let values = boola(&b, "rv_zero_before_clip")?;
            anyhow::ensure!(values.null_count() == 0, "null zero flags");
            Some(values)
        } else { None };
        for i in 0..b.num_rows() {
            day.push(d.value(i));
            slot.push(sl.value(i));
            code.push(c.value(i).to_owned());
            session.push(se.value(i).to_owned());
            block.push(bl.value(i));
            member.push(me.value(i));
            observed.push(ob.value(i));
            own.push(o.value(i));
            market.push(m.as_ref().map(|values| values.value(i)).unwrap_or(f64::NAN));
            ret.push(r.value(i));
            zero.push(z.as_ref().is_some_and(|values| values.value(i)));
        }
    }
    if own.is_empty() {
        anyhow::bail!("observation input is empty")
    }
    let expected_bins = bins(a.horizon)? as i64;
    if code.iter().any(|value| value != &code[0]) {
        anyhow::bail!("feature input must contain exactly one ts_code")
    }
    for i in 0..own.len() {
        if slot[i] != i as i64 % expected_bins {
            anyhow::bail!("non-canonical slot grid at row {i}")
        }
        if i > 0
            && (day[i] < day[i - 1]
                || (day[i] == day[i - 1] && slot[i] != slot[i - 1] + 1)
                || (day[i] > day[i - 1] && slot[i] != 0))
        {
            anyhow::bail!("observation rows are not sorted on a continuous day/slot grid")
        }
    }
    if let Some(path) = &a.market_input {
        let rd = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()?;
        let mut market_day = vec![];
        let mut market_slot = vec![];
        let mut values = vec![];
        for batch in rd {
            let batch = batch?;
            let d = datea(&batch, "trade_date")?;
            let sl = i64a(&batch, "slot")?;
            let m = f(&batch, "market_log_rv")?;
            for i in 0..batch.num_rows() {
                market_day.push(d.value(i));
                market_slot.push(sl.value(i));
                values.push(m.value(i));
            }
        }
        if values.len() != own.len() {
            anyhow::bail!("market row count does not match observation grid")
        }
        for i in 0..own.len() {
            if day[i] != market_day[i] || slot[i] != market_slot[i] || !values[i].is_finite() {
                anyhow::bail!("market keys or values do not match observation grid at row {i}")
            }
        }
        market = values;
    } else if a.scheme == "augmented" && market.iter().any(|value| !value.is_finite()) {
        anyhow::bail!("augmented features require --market-input for canonical observations")
    }
    let mut industry = vec![];
    let mut cluster = vec![];
    let mut random_group = vec![];
    if !a.channels.is_empty() {
        anyhow::ensure!(a.model != "lasso", "custom channels do not define an author LASSO");
        anyhow::ensure!(a.channels[0] == "own", "first channel must be own");
        anyhow::ensure!(a.channels.iter().all(|c| ["own", "market", "industry", "repeat_market", "cluster", "random"].contains(&c.as_str())), "unknown channel");
        if a.channels.iter().any(|c| c == "market" || c == "repeat_market") {
            anyhow::ensure!(market.iter().all(|v| v.is_finite()), "missing canonical market");
        }
        if a.channels.iter().any(|c| c == "industry") {
            let path = a.industry_input.as_ref().context("industry channel requires --industry-input")?;
            for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()? {
                let batch = batch?;
                let d = datea(&batch, "trade_date")?;
                let sl = i64a(&batch, "slot")?;
                let v = f(&batch, "market_log_rv")?;
                for j in 0..batch.num_rows() {
                    let i = industry.len();
                    anyhow::ensure!(i < own.len() && d.value(j) == day[i] && sl.value(j) == slot[i] && v.value(j).is_finite(), "invalid industry grid at {i}");
                    industry.push(v.value(j));
                }
            }
            anyhow::ensure!(industry.len() == own.len(), "incomplete industry grid");
        }
        for (name, input, values) in [
            ("cluster", &a.cluster_input, &mut cluster),
            ("random", &a.random_group_input, &mut random_group),
        ] {
            if !a.channels.iter().any(|c| c == name) { continue; }
            let path = input.as_ref().context(format!("{name} channel requires an input"))?;
            for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()? {
                let batch = batch?;
                let d = datea(&batch, "trade_date")?;
                let sl = i64a(&batch, "slot")?;
                let v = f(&batch, "market_log_rv")?;
                anyhow::ensure!(v.null_count() == 0 && d.null_count() == 0 && sl.null_count() == 0, "null auxiliary input");
                for j in 0..batch.num_rows() {
                    let i = values.len();
                    anyhow::ensure!(i < own.len() && d.value(j) == day[i] && sl.value(j) == slot[i] && v.value(j).is_finite(), "invalid {name} grid at {i}");
                    values.push(v.value(j));
                }
            }
            anyhow::ensure!(values.len() == own.len(), "incomplete {name} grid");
        }
    }
    let p = 20 * bins(a.horizon)?;
    let hs = windows(a.horizon)?;
    let augmented = a.scheme == "augmented";
    let mut features: Vec<Vec<f64>> = vec![];
    let mut target = vec![];
    let mut keep = vec![];
    for i in 0..own.len() {
        let mut x = vec![];
        if a.model == "har" {
            x.push(own[i]);
            let sources: Vec<&Vec<f64>> = if a.channels.is_empty() { vec![&own, &market] } else {
                a.channels.iter().map(|c| match c.as_str() {
                    "own" => &own, "market" | "repeat_market" => &market,
                    "industry" => &industry, "cluster" => &cluster, "random" => &random_group,
                    _ => unreachable!(),
                }).collect()
            };
            for source in sources {
                if a.channels.is_empty() && std::ptr::eq(source, &market) && !augmented {
                    continue;
                }
                for &w in &hs {
                    x.push(if i + 1 >= w {
                        mean(&source[i + 1 - w..i + 1])
                    } else {
                        f64::NAN
                    });
                }
                if a.horizon != 240 {
                    x.push(if i + 1 >= p {
                        mean(
                            (i + 1 - p..=i)
                                .step_by(bins(a.horizon)?)
                                .map(|j| source[j])
                                .collect::<Vec<_>>()
                                .as_slice(),
                        )
                    } else {
                        f64::NAN
                    });
                }
            }
        } else {
            let channels: Vec<&Vec<f64>> = if !a.channels.is_empty() {
                a.channels.iter().map(|c| match c.as_str() {
                    "own" => &own, "market" | "repeat_market" => &market,
                    "industry" => &industry, "cluster" => &cluster, "random" => &random_group,
                    _ => unreachable!(),
                }).collect()
            } else if a.model == "lasso" {
                vec![&own, &ret]
            } else if augmented {
                vec![&own, &market]
            } else {
                vec![&own]
            };
            if let Some(start) = (i + 1).checked_sub(p) {
                for j in start..=i {
                    for source in &channels {
                        x.push(source[j]);
                    }
                }
            }
        }
        if a.model != "har" && i + 1 < p {
            let channel_count = if !a.channels.is_empty() { a.channels.len() } else if a.model == "lasso" {
                2
            } else if augmented {
                2
            } else {
                1
            };
            x = vec![f64::NAN; p * channel_count];
        }
        // The author preprocesses with ffill before target.shift(-1).  Source
        // completeness remains an audit field, not an additional label filter.
        let y = if i + 1 < own.len() {
            own[i + 1]
        } else {
            f64::NAN
        };
        keep.push(y.is_finite() && x.iter().all(|z| z.is_finite()));
        target.push(y);
        features.push(x);
    }
    let width = features.first().map(|x| x.len()).unwrap_or(0);
    let zero_policy = match a.zero_policy.as_str() {
        "retain" => sample_policy::ZeroPolicy::Retain,
        "origin-only" => sample_policy::ZeroPolicy::OriginOnly,
        "origin-and-target" => sample_policy::ZeroPolicy::OriginAndTarget,
        _ => unreachable!("clap validates the zero policy"),
    };
    let eligible = sample_policy::sample_mask(&zero, 1, zero_policy)?;
    let mut oe = vec![];
    let mut od = vec![];
    let mut ot = vec![];
    let mut oc = vec![];
    let mut os = vec![];
    let mut ob = vec![];
    let mut om = vec![];
    let mut oy = vec![];
    let mut cols: Vec<Vec<f64>> = (0..width).map(|_| vec![]).collect();
    for i in 0..keep.len() {
        if keep[i] {
            od.push(day[i]);
            ot.push(day[i + 1]);
            oc.push(code[i].as_str());
            os.push(session[i].as_str());
            ob.push(block[i]);
            om.push(member[i]);
            oy.push(target[i]);
            oe.push(eligible[i]);
            for j in 0..width {
                cols[j].push(features[i][j]);
            }
        }
    }
    let mut fields = vec![
        Field::new("trade_date", DataType::Date32, false),
        Field::new("target_trade_date", DataType::Date32, false),
        Field::new("ts_code", DataType::Utf8, false),
        Field::new("session", DataType::Utf8, false),
        Field::new("time_block", DataType::Int16, false),
        Field::new("is_member", DataType::Boolean, false),
        Field::new("target_log_rv", DataType::Float64, false),
        Field::new("sample_eligible", DataType::Boolean, false),
    ];
    for j in 0..width {
        fields.push(Field::new(format!("f_{j:04}"), DataType::Float64, false));
    }
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(Date32Array::from(od)),
        Arc::new(Date32Array::from(ot)),
        Arc::new(StringArray::from(oc)),
        Arc::new(StringArray::from(os)),
        Arc::new(Int16Array::from(ob)),
        Arc::new(BooleanArray::from(om)),
        Arc::new(Float64Array::from(oy)),
        Arc::new(BooleanArray::from(oe)),
    ];
    for c in cols {
        arrays.push(Arc::new(Float64Array::from(c)));
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), arrays)?;
    fs::create_dir_all(a.output.parent().context("output parent")?)?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let mut w = ArrowWriter::try_new(File::create(&a.output)?, schema, Some(props))?;
    w.write(&batch)?;
    w.close()?;
    println!("{{\"rows\":{},\"features\":{}}}", batch.num_rows(), width);
    Ok(())
}
