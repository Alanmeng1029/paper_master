//! Native feature producer for research_v2.
//! It intentionally consumes the durable interval layer, never raw prices.
use anyhow::{Context, Result};
use arrow::array::{Array, ArrayRef, BooleanArray, Date32Array, Float64Array, Int16Array, StringArray, UInt32Array};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use clap::Parser;
use chrono::{Datelike, Duration, NaiveDate};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)] research_root: PathBuf,
    #[arg(long)] output: PathBuf,
    #[arg(long)] pool: String,
    #[arg(long)] horizon: i16,
    #[arg(long, default_value_t=1e-12)] log_floor: f64,
    #[arg(long, default_value_t=42)] seed: i32,
}
#[derive(Clone)] struct Member { from:i32, to:Option<i32>, index:String }
#[derive(Clone)] struct Row { day:i32, code:String, session:String, block:i16, last:u8, rv:f64, log:f64, complete:bool }
fn s(b:&RecordBatch,n:&str)->Result<StringArray>{let x=cast(b.column_by_name(n).context(n.to_string())?,&DataType::Utf8)?;Ok(x.as_any().downcast_ref::<StringArray>().context(n.to_string())?.clone())}
fn f(b:&RecordBatch,n:&str)->Result<Float64Array>{let x=cast(b.column_by_name(n).context(n.to_string())?,&DataType::Float64)?;Ok(x.as_any().downcast_ref::<Float64Array>().context(n.to_string())?.clone())}
fn i16a(b:&RecordBatch,n:&str)->Result<Int16Array>{let x=cast(b.column_by_name(n).context(n.to_string())?,&DataType::Int16)?;Ok(x.as_any().downcast_ref::<Int16Array>().context(n.to_string())?.clone())}
fn boola(b:&RecordBatch,n:&str)->Result<BooleanArray>{b.column_by_name(n).context(n.to_string())?.as_any().downcast_ref::<BooleanArray>().context(n.to_string()).cloned()}
fn datea(b:&RecordBatch,n:&str)->Result<Date32Array>{b.column_by_name(n).context(n.to_string())?.as_any().downcast_ref::<Date32Array>().context(n.to_string()).cloned()}
fn u8a(b:&RecordBatch,n:&str)->Result<arrow::array::UInt8Array>{let x=cast(b.column_by_name(n).context(n.to_string())?,&DataType::UInt8)?;Ok(x.as_any().downcast_ref::<arrow::array::UInt8Array>().context(n.to_string())?.clone())}
fn files(root:&Path)->Result<Vec<PathBuf>>{let mut out=vec![];for y in fs::read_dir(root)?{let y=y?.path();if !y.is_dir(){continue}for d in fs::read_dir(y)?{let p=d?.path().join("intervals.parquet");if p.exists(){out.push(p)}}}out.sort();Ok(out)}
fn member_map(root:&Path)->Result<HashMap<String,Vec<Member>>>{let mut m:HashMap<String,Vec<Member>>=HashMap::new();let rd=ParquetRecordBatchReaderBuilder::try_new(File::open(root.join("reference/membership_intervals.parquet"))?)?.build()?;for b in rd{let b=b?;let code=s(&b,"ts_code")?;let index=s(&b,"index_code")?;let from=datea(&b,"effective_from")?;let to=datea(&b,"effective_to")?;for i in 0..b.num_rows(){m.entry(code.value(i).to_string()).or_default().push(Member{from:from.value(i),to:if to.is_null(i){None}else{Some(to.value(i))},index:index.value(i).to_string()});}}Ok(m)}
fn month_key(day:i32)->i32{let d=NaiveDate::from_ymd_opt(1970,1,1).unwrap()+Duration::days(day as i64);(NaiveDate::from_ymd_opt(d.year(),d.month(),1).unwrap()-NaiveDate::from_ymd_opt(1970,1,1).unwrap()).num_days() as i32}
fn in_pool(m:&HashMap<String,Vec<Member>>,liquid:&HashMap<i32,std::collections::HashSet<String>>,code:&str,day:i32,pool:&str)->bool{if pool=="liquid100"{return liquid.get(&month_key(day)).map(|x|x.contains(code)).unwrap_or(false)}m.get(code).map(|xs|xs.iter().any(|x|x.from<=day&&x.to.map(|v|day<v).unwrap_or(true)&&(pool=="union"||x.index==if pool=="csi300"{"000300.SH"}else{"000905.SH"}))).unwrap_or(false)}
fn liquid_map(root:&Path)->Result<HashMap<i32,std::collections::HashSet<String>>>{let mut out=HashMap::new();let rd=ParquetRecordBatchReaderBuilder::try_new(File::open(root.join("reference/liquid100_monthly.parquet"))?)?.build()?;for b in rd{let b=b?;let month=datea(&b,"month")?;let code=s(&b,"ts_code")?;for i in 0..b.num_rows(){out.entry(month.value(i)).or_insert_with(std::collections::HashSet::new).insert(code.value(i).into());}}Ok(out)}
fn calendar(root:&Path)->Result<(Vec<i32>,HashMap<i32,usize>)>{let rd=ParquetRecordBatchReaderBuilder::try_new(File::open(root.join("reference/trading_calendar.parquet"))?)?.build()?;let mut d=vec![];for b in rd{let b=b?;let x=datea(&b,"trade_date")?;let ok=boola(&b,"is_observed_market_day")?;for i in 0..b.num_rows(){if ok.value(i){d.push(x.value(i))}}}d.sort();let ix=d.iter().enumerate().map(|(i,x)|(*x,i)).collect();Ok((d,ix))}
fn main()->Result<()> {let a=Args::parse();if !["union","csi300","csi500","liquid100"].contains(&a.pool.as_str()){anyhow::bail!("unknown pool")};let members=member_map(&a.research_root)?;let liquid=liquid_map(&a.research_root)?;let (days,day_ix)=calendar(&a.research_root)?;let mut rows=vec![];
 for p in files(&a.research_root.join("intervals"))?{let rd=ParquetRecordBatchReaderBuilder::try_new(File::open(p)?)?.build()?;for b in rd{let b=b?;let day=datea(&b,"trade_date")?;let code=s(&b,"ts_code")?;let ses=s(&b,"session")?;let block=i16a(&b,"time_block")?;let h=i16a(&b,"horizon_minutes")?;let last=u8a(&b,"last_minute_index")?;let rv=f(&b,"rv_1m")?;let log=f(&b,"log_rv")?;let ok=boola(&b,"is_complete")?;for i in 0..b.num_rows(){if h.value(i)==a.horizon&&in_pool(&members,&liquid,code.value(i),day.value(i),&a.pool){rows.push(Row{day:day.value(i),code:code.value(i).into(),session:ses.value(i).into(),block:block.value(i),last:last.value(i),rv:rv.value(i),log:log.value(i),complete:ok.value(i)})}}}}
 let mut by:HashMap<(String,i32,String,i16),usize>=HashMap::new();let mut market:HashMap<(i32,String,i16),(u32,f64)>=HashMap::new();let mut daily:HashMap<(String,i32),f64>=HashMap::new();let mut expect:HashMap<i32,u32>=HashMap::new();
 for d in &days{let n=if a.pool=="liquid100"{liquid.get(&month_key(*d)).map(|x|x.len() as u32).unwrap_or(0)}else{let mut n=0;for xs in members.values(){if xs.iter().any(|x|x.from<=*d&&x.to.map(|v|*d<v).unwrap_or(true)&&(a.pool=="union"||x.index==if a.pool=="csi300"{"000300.SH"}else{"000905.SH"})){n+=1}}n};expect.insert(*d,n);}
 for (i,r) in rows.iter().enumerate(){by.insert((r.code.clone(),r.day,r.session.clone(),r.block),i);if r.complete{let e=market.entry((r.day,r.session.clone(),r.block)).or_insert((0,0.));e.0+=1;e.1+=r.log;*daily.entry((r.code.clone(),r.day)).or_insert(0.)+=r.rv;}}
 let mut od=Vec::new();let mut oc=Vec::new();let mut os=Vec::new();let mut ob=Vec::new();let mut of=Vec::new();let mut ol=Vec::new();let mut olog=Vec::new();let mut otarget=Vec::new();let mut omn:Vec<Option<u32>>=Vec::new();let mut ome=Vec::new();let mut coverage:Vec<Option<f64>>=Vec::new();let mut omc=Vec::new();let mut od1=Vec::new();let mut od5=Vec::new();let mut od21=Vec::new();let mut seas=Vec::new();let mut slots:Vec<Vec<Option<f64>>>=(0..21).map(|_|vec![]).collect();
 for r in &rows{let Some(&ni)=by.get(&(r.code.clone(),r.day,r.session.clone(),r.block+1)) else{continue};let next=&rows[ni];if !next.complete{continue};let Some(&di)=day_ix.get(&r.day) else{continue};let lagd=|n:usize|->Option<f64>{if di<n{return None}daily.get(&(r.code.clone(),days[di-n])).map(|v|v.max(a.log_floor).ln())};let d1=lagd(1);let d5=(1..=5).map(lagd).collect::<Option<Vec<_>>>().map(|v|v.iter().sum::<f64>()/5.);let d21=(1..=21).map(lagd).collect::<Option<Vec<_>>>().map(|v|v.iter().sum::<f64>()/21.);let mut sl=vec![];let mut tl=vec![];for n in 1..=21{let prev=if di<n{None}else{by.get(&(r.code.clone(),days[di-n],r.session.clone(),r.block)).map(|i|rows[*i].log)};sl.push(prev);let target=if di<n{None}else{by.get(&(r.code.clone(),days[di-n],r.session.clone(),r.block+1)).map(|i|rows[*i].log)};tl.push(target);}let season=tl.iter().copied().collect::<Option<Vec<_>>>().map(|v|v.iter().sum::<f64>()/21.);let market_value=market.get(&(r.day,r.session.clone(),r.block)).copied();let (n,sum)=market_value.unwrap_or((0,0.));let expected=*expect.get(&r.day).unwrap_or(&0);let loo=if r.complete&&n>1{Some((sum-r.log)/(n as f64-1.))}else{None};od.push(r.day);oc.push(r.code.clone());os.push(r.session.clone());ob.push(r.block);of.push(r.last);ol.push(r.last.saturating_add(a.horizon as u8));olog.push(r.log);otarget.push(next.log);omn.push(market_value.map(|x|x.0));ome.push(expected);coverage.push(market_value.map(|x|if expected>0{x.0 as f64/expected as f64}else{0.}));omc.push(loo);od1.push(d1);od5.push(d5);od21.push(d21);seas.push(season);for (i,v) in sl.into_iter().enumerate(){slots[i].push(v)}}
 let mut fields=vec![Field::new("trade_date",DataType::Date32,false),Field::new("ts_code",DataType::Utf8,false),Field::new("session",DataType::Utf8,false),Field::new("time_block",DataType::Int16,false),Field::new("origin_minute_index",DataType::UInt8,false),Field::new("target_end_minute_index",DataType::UInt8,false),Field::new("log_rv",DataType::Float64,false),Field::new("target_log_rv",DataType::Float64,false),Field::new("market_n",DataType::UInt32,true),Field::new("expected_member_n",DataType::UInt32,false),Field::new("market_coverage",DataType::Float64,true),Field::new("market_loo_current",DataType::Float64,true),Field::new("own_daily_lag_1",DataType::Float64,true),Field::new("own_daily_lag_5",DataType::Float64,true),Field::new("own_daily_lag_21",DataType::Float64,true),Field::new("target_slot_seasonality_21",DataType::Float64,true)];for i in 1..=21{fields.push(Field::new(format!("own_slot_lag_{i}"),DataType::Float64,true));}
 let mut cols:Vec<ArrayRef>=vec![Arc::new(Date32Array::from(od)),Arc::new(StringArray::from(oc)),Arc::new(StringArray::from(os)),Arc::new(Int16Array::from(ob)),Arc::new(arrow::array::UInt8Array::from(of)),Arc::new(arrow::array::UInt8Array::from(ol)),Arc::new(Float64Array::from(olog)),Arc::new(Float64Array::from(otarget)),Arc::new(UInt32Array::from(omn)),Arc::new(UInt32Array::from(ome)),Arc::new(Float64Array::from(coverage)),Arc::new(Float64Array::from(omc)),Arc::new(Float64Array::from(od1)),Arc::new(Float64Array::from(od5)),Arc::new(Float64Array::from(od21)),Arc::new(Float64Array::from(seas))];for v in slots{cols.push(Arc::new(Float64Array::from(v)));}let schema=Arc::new(Schema::new(fields));let batch=RecordBatch::try_new(schema.clone(),cols)?;fs::create_dir_all(a.output.parent().context("output parent")?)?;let props=WriterProperties::builder().set_compression(Compression::ZSTD(Default::default())).build();let mut w=ArrowWriter::try_new(File::create(&a.output)?,schema,Some(props))?;w.write(&batch)?;w.close()?;println!("{{\"rows\":{}}}",batch.num_rows());Ok(())}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn month_key_maps_every_day_to_its_month_start() {
        let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
        let jan = (NaiveDate::from_ymd_opt(2022, 1, 1).unwrap() - epoch).num_days() as i32;
        let jan_late = (NaiveDate::from_ymd_opt(2022, 1, 31).unwrap() - epoch).num_days() as i32;
        let feb = (NaiveDate::from_ymd_opt(2022, 2, 1).unwrap() - epoch).num_days() as i32;
        assert_eq!(month_key(jan), jan);
        assert_eq!(month_key(jan_late), jan);
        assert_eq!(month_key(feb), feb);
    }
}
