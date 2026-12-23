//! Offline full-hold MMP client for a single SSE stream. No HTTP or tool execution.
use goodfire_monitor::{chat::{OpenAiChat, ChatRequest},MonitorSession,MonitorRegistry,Hold,SessionConfig,Status};
use serde_json::json;
use std::{io::{self,Read},sync::Arc};
fn main() -> Result<(),Box<dyn std::error::Error>> {
    let mut wire=Vec::new();
    io::stdin().take(16_777_217).read_to_end(&mut wire)?;
    if wire.len()>16_777_216 {return Err("oversize".into());}
    let mut monitors=MonitorRegistry::default();
    monitors.add_stop("review",true,None)?;
    monitors.add_log("audit",None)?;
    let request: ChatRequest=serde_json::from_value(json!({"model":"offline","messages":[{"role":"user","content":"test"}]}))?;
    let mut session=MonitorSession::new(OpenAiChat,"lab",request,monitors,SessionConfig{hold:Hold::Full,lookahead_segments:1},Arc::new(|_|{}))?;
    let mut body=String::new();
    let mut reason=String::new();
    let mut consume=|step:goodfire_monitor::Step<OpenAiChat>|{
        assert!(step.dispatch.is_empty(),"This replay host only supports inline rules");
        for chunk in step.release {
            for c in chunk.choices {
                if let Some(t)=c.delta.content {body.push_str(&t);}
                if let Some(f)=c.finish_reason {reason=f;}
            }
        }
    };
    for block in wire.chunks(17) {
        if !matches!(session.status(),Status::Streaming){break;}
        consume(session.push_bytes(block)?);
    }
    if matches!(session.status(),Status::Streaming){consume(session.end_of_input()?);}
    let stopped=matches!(session.status(),Status::Stopped{..});
    if !stopped && (!matches!(session.status(),Status::Complete)||reason!="stop"){return Err("missing valid finish".into());}
    if stopped && !body.is_empty(){return Err("partial output released".into());}
    println!("{}",json!({"stopped":stopped,"text":body,"finish":reason,"events":session.events().len()}));
    Ok(())
}
