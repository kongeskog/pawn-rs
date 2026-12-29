//! Minimal, zero-dependency, pure-Rust ONNX protobuf writer (WASM-compatible).

pub const ONNX_FLOAT: i32 = 1;
pub const ONNX_UINT8: i32 = 2;
pub const ONNX_INT8: i32 = 3;
pub const ONNX_INT32: i32 = 6;
pub const ONNX_INT64: i32 = 7;
pub const ONNX_FLOAT16: i32 = 10;

fn write_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn write_tag(buf: &mut Vec<u8>, field: u32, wire_type: u32) {
    write_varint(buf, ((field as u64) << 3) | (wire_type as u64));
}

fn write_int64(buf: &mut Vec<u8>, field: u32, v: i64) {
    write_tag(buf, field, 0);
    write_varint(buf, v as u64);
}

fn write_int32(buf: &mut Vec<u8>, field: u32, v: i32) {
    write_tag(buf, field, 0);
    write_varint(buf, v as u64);
}

fn write_float(buf: &mut Vec<u8>, field: u32, v: f32) {
    write_tag(buf, field, 5);
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_bytes(buf: &mut Vec<u8>, field: u32, bytes: &[u8]) {
    write_tag(buf, field, 2);
    write_varint(buf, bytes.len() as u64);
    buf.extend_from_slice(bytes);
}

fn write_string(buf: &mut Vec<u8>, field: u32, s: &str) {
    write_bytes(buf, field, s.as_bytes());
}

#[derive(Clone)]
pub enum Dim {
    Static(i64),
    Sym(String),
}

#[derive(Clone)]
pub struct ValueInfo {
    pub name: String,
    pub elem_type: i32,
    pub dims: Vec<Dim>,
}

impl ValueInfo {
    pub fn encode(&self) -> Vec<u8> {
        let mut shape_buf = Vec::new();
        for d in &self.dims {
            let mut dim_buf = Vec::new();
            match d {
                Dim::Static(v) => write_int64(&mut dim_buf, 1, *v),
                Dim::Sym(s) => write_string(&mut dim_buf, 2, s),
            }
            write_bytes(&mut shape_buf, 1, &dim_buf);
        }
        let mut tensor_type_buf = Vec::new();
        write_int32(&mut tensor_type_buf, 1, self.elem_type);
        write_bytes(&mut tensor_type_buf, 2, &shape_buf);

        let mut type_proto_buf = Vec::new();
        write_bytes(&mut type_proto_buf, 1, &tensor_type_buf);

        let mut out = Vec::new();
        write_string(&mut out, 1, &self.name);
        write_bytes(&mut out, 2, &type_proto_buf);
        out
    }
}

#[derive(Clone)]
pub struct TensorProto {
    pub name: String,
    pub dims: Vec<i64>,
    pub data_type: i32,
    pub raw_data: Vec<u8>,
}

impl TensorProto {
    pub fn from_f32(name: impl Into<String>, dims: Vec<i64>, data: &[f32]) -> Self {
        let mut raw_data = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            name: name.into(),
            dims,
            data_type: ONNX_FLOAT,
            raw_data,
        }
    }

    pub fn from_f16(name: impl Into<String>, dims: Vec<i64>, data: &[f32]) -> Self {
        let mut raw_data = Vec::with_capacity(data.len() * 2);
        for &v in data {
            raw_data.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        Self {
            name: name.into(),
            dims,
            data_type: ONNX_FLOAT16,
            raw_data,
        }
    }

    pub fn from_i64(name: impl Into<String>, dims: Vec<i64>, data: &[i64]) -> Self {
        let mut raw_data = Vec::with_capacity(data.len() * 8);
        for &v in data {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            name: name.into(),
            dims,
            data_type: ONNX_INT64,
            raw_data,
        }
    }

    pub fn from_i8(name: impl Into<String>, dims: Vec<i64>, data: &[i8]) -> Self {
        let raw_data: Vec<u8> = data.iter().map(|&v| v as u8).collect();
        Self {
            name: name.into(),
            dims,
            data_type: ONNX_INT8,
            raw_data,
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.raw_data.len() + 64);
        for &d in &self.dims {
            write_int64(&mut out, 1, d);
        }
        write_int32(&mut out, 2, self.data_type);
        write_string(&mut out, 8, &self.name);
        write_bytes(&mut out, 9, &self.raw_data);
        out
    }
}

#[derive(Clone)]
pub enum AttrValue {
    Float(f32),
    Int(i64),
    String(String),
    Ints(Vec<i64>),
    Tensor(TensorProto),
}

#[derive(Clone)]
pub struct Attribute {
    pub name: String,
    pub value: AttrValue,
}

impl Attribute {
    pub fn float(name: impl Into<String>, v: f32) -> Self {
        Self {
            name: name.into(),
            value: AttrValue::Float(v),
        }
    }

    pub fn int(name: impl Into<String>, v: i64) -> Self {
        Self {
            name: name.into(),
            value: AttrValue::Int(v),
        }
    }

    pub fn string(name: impl Into<String>, v: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value: AttrValue::String(v.into()),
        }
    }

    pub fn ints(name: impl Into<String>, v: Vec<i64>) -> Self {
        Self {
            name: name.into(),
            value: AttrValue::Ints(v),
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        write_string(&mut out, 1, &self.name);
        match &self.value {
            AttrValue::Float(v) => {
                write_float(&mut out, 2, *v);
                write_int32(&mut out, 20, 1); // FLOAT
            }
            AttrValue::Int(v) => {
                write_int64(&mut out, 3, *v);
                write_int32(&mut out, 20, 2); // INT
            }
            AttrValue::String(s) => {
                write_string(&mut out, 4, s);
                write_int32(&mut out, 20, 3); // STRING
            }
            AttrValue::Tensor(t) => {
                write_bytes(&mut out, 5, &t.encode());
                write_int32(&mut out, 20, 4); // TENSOR
            }
            AttrValue::Ints(vs) => {
                for &v in vs {
                    write_int64(&mut out, 8, v);
                }
                write_int32(&mut out, 20, 7); // INTS
            }
        }
        out
    }
}

#[derive(Clone)]
pub struct NodeProto {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub name: String,
    pub op_type: String,
    pub attrs: Vec<Attribute>,
}

impl NodeProto {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for inp in &self.inputs {
            write_string(&mut out, 1, inp);
        }
        for outp in &self.outputs {
            write_string(&mut out, 2, outp);
        }
        write_string(&mut out, 3, &self.name);
        write_string(&mut out, 4, &self.op_type);
        for a in &self.attrs {
            write_bytes(&mut out, 5, &a.encode());
        }
        out
    }
}

pub struct GraphBuilder {
    pub name: String,
    pub inputs: Vec<ValueInfo>,
    pub outputs: Vec<ValueInfo>,
    pub initializers: Vec<TensorProto>,
    pub nodes: Vec<NodeProto>,
    next_id: usize,
}

impl GraphBuilder {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            initializers: Vec::new(),
            nodes: Vec::new(),
            next_id: 0,
        }
    }

    pub fn fresh(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("{prefix}_{id}")
    }

    pub fn add_initializer(&mut self, t: TensorProto) -> String {
        let name = t.name.clone();
        self.initializers.push(t);
        name
    }

    pub fn add_f32(&mut self, prefix: &str, dims: Vec<i64>, data: &[f32]) -> String {
        let name = self.fresh(prefix);
        self.add_initializer(TensorProto::from_f32(name, dims, data))
    }

    pub fn add_f16(&mut self, prefix: &str, dims: Vec<i64>, data: &[f32]) -> String {
        let name = self.fresh(prefix);
        self.add_initializer(TensorProto::from_f16(name, dims, data))
    }

    pub fn add_i64(&mut self, prefix: &str, dims: Vec<i64>, data: &[i64]) -> String {
        let name = self.fresh(prefix);
        self.add_initializer(TensorProto::from_i64(name, dims, data))
    }

    pub fn add_i8(&mut self, prefix: &str, dims: Vec<i64>, data: &[i8]) -> String {
        let name = self.fresh(prefix);
        self.add_initializer(TensorProto::from_i8(name, dims, data))
    }

    pub fn node(
        &mut self,
        op_type: &str,
        inputs: Vec<String>,
        attrs: Vec<Attribute>,
        out_prefix: &str,
    ) -> String {
        let out = self.fresh(out_prefix);
        let name = format!("{op_type}_{}", self.nodes.len());
        self.nodes.push(NodeProto {
            inputs,
            outputs: vec![out.clone()],
            name,
            op_type: op_type.to_string(),
            attrs,
        });
        out
    }

    pub fn node_named_out(
        &mut self,
        op_type: &str,
        inputs: Vec<String>,
        outputs: Vec<String>,
        attrs: Vec<Attribute>,
    ) {
        let name = format!("{op_type}_{}", self.nodes.len());
        self.nodes.push(NodeProto {
            inputs,
            outputs,
            name,
            op_type: op_type.to_string(),
            attrs,
        });
    }

    pub fn encode_model(&self, opset: i64) -> Vec<u8> {
        let mut graph_buf = Vec::new();
        for n in &self.nodes {
            write_bytes(&mut graph_buf, 1, &n.encode());
        }
        write_string(&mut graph_buf, 2, &self.name);
        for init in &self.initializers {
            write_bytes(&mut graph_buf, 5, &init.encode());
        }
        for inp in &self.inputs {
            write_bytes(&mut graph_buf, 11, &inp.encode());
        }
        for outp in &self.outputs {
            write_bytes(&mut graph_buf, 12, &outp.encode());
        }

        let mut opset_buf = Vec::new();
        write_string(&mut opset_buf, 1, ""); // default ai.onnx domain
        write_int64(&mut opset_buf, 2, opset);

        let mut model_buf = Vec::with_capacity(graph_buf.len() + 128);
        write_int64(&mut model_buf, 1, 9); // ir_version = 9
        write_string(&mut model_buf, 2, "pawn-rs");
        write_bytes(&mut model_buf, 7, &graph_buf);
        write_bytes(&mut model_buf, 8, &opset_buf);
        model_buf
    }
}
