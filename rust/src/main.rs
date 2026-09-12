use anyhow::{Context, Result};
use arrow::array::{Array, ArrayRef, BooleanArray, Date32Array, Float64Array, Int16Array, Int32Array, StringArray, UInt32Array, UInt8Array};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use chrono::NaiveDate;
use clap::Parser;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::file::properties::WriterProperties;
use parquet::basic::Compression;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Parser, Debug)]
struct Args {
    /// Quant_Alpha lake root; read-only input.
    #[arg(long)]
    source_root: PathBuf,
    /// reference_v1 created by the Python command.
    #[arg(long)]
    reference_root: PathBuf,
    /// Target directory for Rust benchmark output.
    #[arg(long)]
    output_root: PathBuf,
    #[arg(long)]
    trade_date: String,
    #[arg(long, default_value_t = 1e-12)]
    log_floor: f64,
}

#[derive(Clone)]
struct Bar { minute: u8, close: f64, volume: i64, amount: f64 }

#[derive(Default)]
struct Base { n: u32, sum_sq: f64, sum: f64, volume: i64, amount: f64, first: u8, last: u8 }

fn col_str(batch: &RecordBatch, name: &str) -> Result<StringArray> {
    let x = cast(batch.column_by_name(name).with_context(|| name.to_owned())?, &DataType::Utf8)?;
    Ok(x.as_any().downcast_ref::<StringArray>().with_context(|| name.to_owned())?.clone())
}
fn col_f64(batch: &RecordBatch, name: &str) -> Result<Float64Array> {
    let x = cast(batch.column_by_name(name).with_context(|| name.to_owned())?, &DataType::Float64)?;
    Ok(x.as_any().downcast_ref::<Float64Array>().with_context(|| name.to_owned())?.clone())
}
fn col_u8(batch: &RecordBatch, name: &str) -> Result<UInt8Array> {
    let x = cast(batch.column_by_name(name).with_context(|| name.to_owned())?, &DataType::UInt8)?;
    Ok(x.as_any().downcast_ref::<UInt8Array>().with_context(|| name.to_owned())?.clone())
}
fn col_i64(batch: &RecordBatch, name: &str) -> Result<arrow::array::Int64Array> {
    let x = cast(batch.column_by_name(name).with_context(|| name.to_owned())?, &DataType::Int64)?;
    Ok(x.as_any().downcast_ref::<arrow::array::Int64Array>().with_context(|| name.to_owned())?.clone())
}

fn parquet_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut result: Vec<_> = fs::read_dir(dir)?.filter_map(|x| x.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "parquet")).collect();
    result.sort(); Ok(result)
}

fn universe(root: &Path, day: i32) -> Result<HashSet<String>> {
    let file = root.join("legacy_index_membership.parquet");
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&file)? )?.build()?;
    let mut members = HashSet::new();
    for batch in reader {
        let batch = batch?;
        let codes = col_str(&batch, "ts_code")?;
        let from = batch.column_by_name("effective_from").context("effective_from")?.as_any().downcast_ref::<Date32Array>().context("effective_from Date32")?;
        let until = batch.column_by_name("effective_to").context("effective_to")?.as_any().downcast_ref::<Date32Array>().context("effective_to Date32")?;
        for i in 0..batch.num_rows() {
            if !codes.is_null(i) && !from.is_null(i) && from.value(i) <= day && (until.is_null(i) || until.value(i) > day) { members.insert(codes.value(i).to_owned()); }
        }
    }
    Ok(members)
}

fn load_bars(root: &Path, day: &str, members: &HashSet<String>) -> Result<BTreeMap<String, Vec<Bar>>> {
    let dir = root.join("canonical/minute").join(format!("year={}", &day[..4])).join(format!("month={}", &day[5..7])).join(format!("trade_date={day}"));
    let mut result: BTreeMap<String, Vec<Bar>> = BTreeMap::new();
    for path in parquet_paths(&dir)? {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&path)?)?;
        let schema = builder.schema().clone();
        let fields = ["ts_code", "minute_index", "close", "volume_share", "amount_cny"];
        let positions: Vec<_> = fields.iter().map(|x| schema.index_of(x).with_context(|| *x)).collect::<Result<_>>()?;
        let projection = ProjectionMask::roots(builder.metadata().file_metadata().schema_descr(), positions);
        let reader = builder.with_projection(projection).with_batch_size(65_536).build()?;
        for batch in reader {
            let batch = batch?; let codes = col_str(&batch, "ts_code")?; let minute = col_u8(&batch, "minute_index")?;
            let close = col_f64(&batch, "close")?; let volume = col_i64(&batch, "volume_share")?; let amount = col_f64(&batch, "amount_cny")?;
            for i in 0..batch.num_rows() {
                if !codes.is_null(i) && !minute.is_null(i) && !close.is_null(i) && !volume.is_null(i) && !amount.is_null(i) {
                    let code = codes.value(i); if members.contains(code) { result.entry(code.to_owned()).or_default().push(Bar { minute: minute.value(i), close: close.value(i), volume: volume.value(i), amount: amount.value(i) }); }
                }
            }
        }
    }
    for bars in result.values_mut() { bars.sort_by_key(|x| x.minute); }
    Ok(result)
}

fn base_schema() -> Arc<Schema> { Arc::new(Schema::new(vec![
    Field::new("trade_date", DataType::Date32, false), Field::new("ts_code", DataType::Utf8, false), Field::new("session", DataType::Utf8, false), Field::new("return_block_5m", DataType::Int16, false), Field::new("first_minute_index", DataType::UInt8, false), Field::new("last_minute_index", DataType::UInt8, false), Field::new("n_adjacent_one_minute_returns", DataType::UInt32, false), Field::new("rv_1m_sum", DataType::Float64, false), Field::new("rv_5m_return_sq", DataType::Float64, false), Field::new("volume_share", DataType::Int64, false), Field::new("amount_cny", DataType::Float64, false), Field::new("is_complete_5m", DataType::Boolean, false), Field::new("universe_member_count", DataType::Int32, false), Field::new("universe_status", DataType::Utf8, false),
])) }
fn panel_schema() -> Arc<Schema> { Arc::new(Schema::new(vec![
    Field::new("trade_date", DataType::Date32, false), Field::new("ts_code", DataType::Utf8, false), Field::new("session", DataType::Utf8, false), Field::new("time_block", DataType::Int16, false), Field::new("first_minute_index", DataType::UInt8, false), Field::new("last_minute_index", DataType::UInt8, false), Field::new("n_one_minute_returns", DataType::UInt32, false), Field::new("rv_1m", DataType::Float64, false), Field::new("rv_5m", DataType::Float64, false), Field::new("log_rv_1m_raw", DataType::Float64, true), Field::new("log_rv_1m_floor", DataType::Float64, false), Field::new("log_rv_5m_raw", DataType::Float64, true), Field::new("log_rv_5m_floor", DataType::Float64, false), Field::new("is_complete_30m", DataType::Boolean, false), Field::new("universe_member_count", DataType::Int32, false), Field::new("universe_status", DataType::Utf8, false),
])) }

fn write(path: &Path, batch: &RecordBatch) -> Result<()> { fs::create_dir_all(path.parent().context("output parent")?)?; let props = WriterProperties::builder().set_compression(Compression::ZSTD(Default::default())).build(); let mut writer = ArrowWriter::try_new(File::create(path)?, batch.schema(), Some(props))?; writer.write(batch)?; writer.close()?; Ok(()) }

fn main() -> Result<()> {
    let args = Args::parse(); let date = NaiveDate::parse_from_str(&args.trade_date, "%Y-%m-%d")?; let day = (date - NaiveDate::from_ymd_opt(1970, 1, 1).unwrap()).num_days() as i32;
    let members = universe(&args.reference_root, day)?; let stocks = load_bars(&args.source_root, &args.trade_date, &members)?; let count = members.len() as i32;
    let mut base: BTreeMap<(String, &'static str, i16), Base> = BTreeMap::new();
    for (code, bars) in &stocks { for pair in bars.windows(2) { let (prev, now) = (&pair[0], &pair[1]); let am = now.minute <= 120; let same_session = (prev.minute <= 120) == am; if !same_session || now.minute != prev.minute + 1 || now.minute == 121 { continue; }
        let session = if am { "AM" } else { "PM" }; let block = if am { ((now.minute - 1) / 5) as i16 } else { ((now.minute - 121) / 5) as i16 };
        let value = (now.close / prev.close).ln(); let entry = base.entry((code.clone(), session, block)).or_insert_with(|| Base { first: now.minute, last: now.minute, ..Default::default() }); entry.n += 1; entry.sum_sq += value * value; entry.sum += value; entry.volume += now.volume; entry.amount += now.amount; entry.first = entry.first.min(now.minute); entry.last = entry.last.max(now.minute);
    }}
    let mut dates=Vec::new(); let mut codes=Vec::new(); let mut sessions=Vec::new(); let mut blocks=Vec::new(); let mut first=Vec::new(); let mut last=Vec::new(); let mut ns=Vec::new(); let mut rv1=Vec::new(); let mut rv5=Vec::new(); let mut vols=Vec::new(); let mut amounts=Vec::new(); let mut complete=Vec::new(); let mut counts=Vec::new(); let mut statuses=Vec::new();
    for ((code, session, block), x) in &base { dates.push(day); codes.push(code.as_str()); sessions.push(*session); blocks.push(*block); first.push(x.first); last.push(x.last); ns.push(x.n); rv1.push(x.sum_sq); rv5.push(x.sum*x.sum); vols.push(x.volume); amounts.push(x.amount); complete.push(x.n==5); counts.push(count); statuses.push("unverified_legacy_membership"); }
    let base_batch=RecordBatch::try_new(base_schema(), vec![Arc::new(Date32Array::from(dates)) as ArrayRef,Arc::new(StringArray::from(codes)),Arc::new(StringArray::from(sessions)),Arc::new(Int16Array::from(blocks)),Arc::new(UInt8Array::from(first)),Arc::new(UInt8Array::from(last)),Arc::new(UInt32Array::from(ns)),Arc::new(Float64Array::from(rv1)),Arc::new(Float64Array::from(rv5)),Arc::new(arrow::array::Int64Array::from(vols)),Arc::new(Float64Array::from(amounts)),Arc::new(BooleanArray::from(complete)),Arc::new(Int32Array::from(counts)),Arc::new(StringArray::from(statuses))])?;
    write(&args.output_root.join("base.parquet"), &base_batch)?;
    // Build 30-minute values from the same ordered 5-minute aggregates.
    let mut panel: BTreeMap<(String, &'static str, i16), Base> = BTreeMap::new();
    for ((code,s,b),x) in &base { let e=panel.entry((code.clone(),*s,*b/6)).or_insert_with(|| Base{first:x.first,last:x.last,..Default::default()}); e.n+=x.n;e.sum_sq+=x.sum_sq;e.sum+=x.sum*x.sum;e.first=e.first.min(x.first);e.last=e.last.max(x.last); }
    let mut pd=Vec::new();let mut pc=Vec::new();let mut ps=Vec::new();let mut pb=Vec::new();let mut pf=Vec::new();let mut pl=Vec::new();let mut pn=Vec::new();let mut pr1=Vec::new();let mut pr5=Vec::new();let mut lr1=Vec::new();let mut lf1=Vec::new();let mut lr5=Vec::new();let mut lf5=Vec::new();let mut pcomplete=Vec::new();let mut pcount=Vec::new();let mut pstatus=Vec::new();
    for ((code,s,b),x) in &panel { pd.push(day);pc.push(code.as_str());ps.push(*s);pb.push(*b);pf.push(x.first);pl.push(x.last);pn.push(x.n);pr1.push(x.sum_sq);pr5.push(x.sum);lr1.push((x.sum_sq>0.0).then(||x.sum_sq.ln()));lf1.push(if x.sum_sq>0.0{x.sum_sq.ln()}else{args.log_floor.ln()});lr5.push((x.sum>0.0).then(||x.sum.ln()));lf5.push(if x.sum>0.0{x.sum.ln()}else{args.log_floor.ln()});pcomplete.push(x.n==30);pcount.push(count);pstatus.push("unverified_legacy_membership"); }
    let panel_batch=RecordBatch::try_new(panel_schema(),vec![Arc::new(Date32Array::from(pd)) as ArrayRef,Arc::new(StringArray::from(pc)),Arc::new(StringArray::from(ps)),Arc::new(Int16Array::from(pb)),Arc::new(UInt8Array::from(pf)),Arc::new(UInt8Array::from(pl)),Arc::new(UInt32Array::from(pn)),Arc::new(Float64Array::from(pr1)),Arc::new(Float64Array::from(pr5)),Arc::new(Float64Array::from(lr1)),Arc::new(Float64Array::from(lf1)),Arc::new(Float64Array::from(lr5)),Arc::new(Float64Array::from(lf5)),Arc::new(BooleanArray::from(pcomplete)),Arc::new(Int32Array::from(pcount)),Arc::new(StringArray::from(pstatus))])?;
    write(&args.output_root.join("panel.parquet"),&panel_batch)?;
    println!("{{\"members\":{},\"observed_symbols\":{},\"base_rows\":{},\"panel_rows\":{}}}",members.len(),stocks.len(),base.len(),panel.len()); Ok(())
}
