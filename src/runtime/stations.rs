//! Fixed CPU stations for the opt-in workstation. Verify packets before decoding.
use crate::{
    Error, Result, TinyEngine,
    contract::identity::{hash, hex},
};
use serde_json::json;
use std::io::{Read, Write};
fn packet(limit: usize) -> Result<(Vec<u8>, String)> {
    let mut data = Vec::new();
    std::io::stdin()
        .lock()
        .take(limit as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|e| Error::option("stdin", "station read failed").io(e))?;
    if data.len() > limit {
        return Err(Error::option("stdin", "oversized station input"));
    }
    let pin = hex(&hash(&data));
    Ok((data, pin))
}
pub(super) fn load() -> Result<TinyEngine> {
    TinyEngine::load(
        &std::env::current_dir()
            .map_err(Error::write)?
            .join("models/Tiny-Qwen4"),
    )
}
#[doc(hidden)]
pub fn workstation_hc() -> Result<()> {
    let (data, pin) = packet(419460)?;
    if !matches!(
        (data.len(), pin.as_str()),
        (
            419460,
            "637c51dc0a179258308687f829e65af8dc48ff2e52c03ac66287b3ec8fd15c36"
        ) | (
            85652,
            "b1b2e80fb43ccb189a5a9763293ba3457e27a2d75c8920badc7ec730446d47bf"
        ) | (
            418033,
            "f06213f301820ccb44a549b74da9622ae15aae672fd25e1c609903247b4a6052"
        )
    ) {
        return Err(Error::option("stdin", "unknown HC input"));
    }
    let engine = load()?;
    let cases = engine.graph.hc_cases(&data)?;
    let result = json!({"receipt":{"model":engine.model_id(),"layout":engine.layout,"input":pin},"cases":cases});
    writeln!(std::io::stdout().lock(), "LFHC1:{result}").map_err(Error::write)
}
#[doc(hidden)]
pub fn workstation_rope() -> Result<()> {
    use crate::cpu::qsa::Rope;
    let (data, pin) = packet(106496)?;
    if data.len() != 106496
        || pin != "7adff7232734dff6f5bbe63f0beb029ad04fe2b96e4e7f531e7987bf16d8eeb2"
    {
        return Err(Error::option("stdin", "unknown RoPE input"));
    }
    let input: Vec<_> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect();
    let mut rows = input.as_slice();
    let mut out = Vec::new();
    let mut apply = |rope: Rope, x: &[f32]| {
        let mut row = x.to_vec();
        rope.apply(&mut row);
        out.extend(row.into_iter().flat_map(f32::to_le_bytes));
    };
    for _ in 0..4 {
        for pos in [0, 1, 255, 256] {
            for (heads, width) in [(16, 64), (2, 64), (4, 128)] {
                for _ in 0..heads {
                    let (x, tail) = rows.split_at(width);
                    rows = tail;
                    apply(Rope::at(pos), x);
                }
            }
        }
    }
    if !rows.is_empty() {
        return Err(Error::compute("unexpected RoPE remainder"));
    }
    for axes in [[1, 2, 3], [1, 3, 2], [0, 0, 0]] {
        apply(Rope::axes(axes), &input[input.len() - 128..]);
    }
    std::io::stdout()
        .lock()
        .write_all(&out)
        .map_err(Error::write)
}
// Layer and mode are bound to each sealed reference operand, not supplied as paths.
const GDN_INPUTS: &[(u8, &str, usize, &str)] = &[
    (
        0,
        "isolated",
        2004288,
        "6e2d480955331ec81d4346a7cb899106d1bbcab9f07fd991fb722922fcd105ac",
    ),
    (
        0,
        "chain",
        1248,
        "b5088926c8c867f647760438de72a5a1814d9d880fac3f2ff8b6a597bb419445",
    ),
    (
        0,
        "split",
        1248,
        "b5088926c8c867f647760438de72a5a1814d9d880fac3f2ff8b6a597bb419445",
    ),
    (
        1,
        "isolated",
        2004288,
        "9132dbf222b562565dc278e3dd4352f99bd514dd0a5af290d47eaab7a9b085e0",
    ),
    (
        1,
        "chain",
        1248,
        "8bcaafca2c38a4f6e53a18e186b839a6e216075c8e07b8c9122a1d0aeecdaa19",
    ),
    (
        1,
        "split",
        1248,
        "8bcaafca2c38a4f6e53a18e186b839a6e216075c8e07b8c9122a1d0aeecdaa19",
    ),
    (
        2,
        "isolated",
        2004288,
        "51e527f321dfcc63892b04d992735eb9ad3cd690ce029248622d9fd47f86db55",
    ),
    (
        2,
        "chain",
        1248,
        "40327201dccb7c15aea5c1f0632f20659f2d49d36dc20f834a8906b07fe1891d",
    ),
    (
        2,
        "split",
        1248,
        "40327201dccb7c15aea5c1f0632f20659f2d49d36dc20f834a8906b07fe1891d",
    ),
    (
        4,
        "isolated",
        2004288,
        "5f25faf1048d808b5dcca17d6ba5af343a2894c2fd0d3aa557e1c250dbcbd9dd",
    ),
    (
        4,
        "chain",
        1248,
        "75f2a3b538a5586bff9a8c207f778e780e4c12d5b9904ef9c22dc649c1880556",
    ),
    (
        4,
        "split",
        1248,
        "75f2a3b538a5586bff9a8c207f778e780e4c12d5b9904ef9c22dc649c1880556",
    ),
    (
        5,
        "isolated",
        2004288,
        "f02b24152d7f27973ba0783a6d370caf9f26978537a2d6c57712338181621939",
    ),
    (
        5,
        "chain",
        1248,
        "3eb1a0265c9ae6dd9275ed4ae5a33cff04698c250a0e35fc81ddf41601d80f8b",
    ),
    (
        5,
        "split",
        1248,
        "3eb1a0265c9ae6dd9275ed4ae5a33cff04698c250a0e35fc81ddf41601d80f8b",
    ),
    (
        6,
        "isolated",
        2004288,
        "5d6b9ed6aa3cb3da052486b0d12fe988caffb6ed09e38864ad76203c0f62e3ff",
    ),
    (
        6,
        "chain",
        1248,
        "0813dcf22f9f32bbfcd3921ae4dd63339fba656488f24e5363d8b364314da5c9",
    ),
    (
        6,
        "split",
        1248,
        "0813dcf22f9f32bbfcd3921ae4dd63339fba656488f24e5363d8b364314da5c9",
    ),
    (
        0,
        "isolated",
        2004288,
        "252a6680897f9fb6f2b22a765cd9884c55e502b2ab89f09cc622c0cb4e30bb75",
    ),
    (
        0,
        "chain",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        0,
        "split",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        0,
        "reverse",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        0,
        "drop",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        0,
        "isolated",
        2004288,
        "ac5e4d5c4289622868f54a3be1edda6cafe1e40669146cc60c42ba0722c5a563",
    ),
    (
        1,
        "isolated",
        2004288,
        "ac5560d03db6d43a4eaaa136d0139554cfb6ff2c045cb305b8f38518558997e9",
    ),
    (
        1,
        "chain",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        1,
        "split",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        1,
        "reverse",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        1,
        "drop",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        1,
        "isolated",
        2004288,
        "bd2942c29bec3e618356ce7b0fd18e8c91fb5229bd1f88ee2151706d8c04a853",
    ),
    (
        2,
        "isolated",
        2004288,
        "683125e58a613ea5e36b394cd3fab75359b66146348d6f026052ba3aae093132",
    ),
    (
        2,
        "chain",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        2,
        "split",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        2,
        "reverse",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        2,
        "drop",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        2,
        "isolated",
        2004288,
        "eebb24a74e41bf0558a058037faac4edc50eb0f42d22e76ea7122d300fb5fdc6",
    ),
    (
        4,
        "isolated",
        2004288,
        "5e0f6493ef0fac621ee7ebbdef2fd21832ba6014deef4584fcda5dba1539de03",
    ),
    (
        4,
        "chain",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        4,
        "split",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        4,
        "reverse",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        4,
        "drop",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        4,
        "isolated",
        2004288,
        "557f826acc020b808fc6ca06d8865ddb825a0c85fc10c4e5eb3c047553e8f359",
    ),
    (
        5,
        "isolated",
        2004288,
        "ffe27cbf0c57bb7f493b12f01e87e9fb65224e1ebf014e653ea7a82ffe99c0cf",
    ),
    (
        5,
        "chain",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        5,
        "split",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        5,
        "reverse",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        5,
        "drop",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        5,
        "isolated",
        2004288,
        "4c228a2c60f4ee64fbbcfa4d4005b93971692cdf0faf7daa18207aed05db87a1",
    ),
    (
        6,
        "isolated",
        2004288,
        "076641611047dc8fc2cde6fe82ec35317e4691d74a67fba3b73d84ebc4dea957",
    ),
    (
        6,
        "chain",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        6,
        "split",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        6,
        "reverse",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        6,
        "drop",
        1248,
        "bc18b7fffe2709ebec067086f77717e3e39f06b4d195fff057245833e538d0ff",
    ),
    (
        6,
        "isolated",
        2004288,
        "0c6ae83306cbcd754ab6a6139284cf34161a2b962217b0e4d96dd5f3673aebcd",
    ),
];
#[doc(hidden)]
pub fn workstation_gdn() -> Result<()> {
    let mut reader = std::io::stdin().lock();
    let mut header = [0; 2];
    let invalid = || Error::option("stdin", "unknown GDN input");
    reader.read_exact(&mut header).map_err(|_| invalid())?;
    let [layer, code] = header;
    let mode = *["isolated", "chain", "split", "reverse", "drop"]
        .get(code as usize)
        .ok_or_else(invalid)?;
    let mut input = Vec::new();
    reader
        .take(2_004_289)
        .read_to_end(&mut input)
        .map_err(|_| invalid())?;
    let pin = hex(&hash(&input));
    if !GDN_INPUTS.contains(&(layer, mode, input.len(), pin.as_str())) {
        return Err(invalid());
    }
    let words: Vec<_> = input
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect();
    let chunks: &[usize] = if matches!(mode, "split" | "drop") {
        &[3, 1, 4, 1, 30]
    } else {
        &[39]
    };
    let mut engine = load()?;
    let data = engine
        .graph
        .probe_gdn(layer as usize, mode, chunks, &words)?;
    let receipt = json!({"model":engine.model_id(),"layout":engine.layout,"layer":layer,"mode":mode,"chunks":chunks,"input":pin,"rows":39});
    let mut out = std::io::stdout().lock();
    out.write_all(b"LFGDN1:")
        .and_then(|_| out.write_all(&data))
        .and_then(|_| writeln!(out, "\nLFGEND:{receipt}"))
        .map_err(Error::write)
}
pub(super) const QSA_INPUTS: &[(u8, u8, usize, &str)] = &[
    (
        3,
        1,
        4342520,
        "ff009ff158090e6f9037d33249d8e7b4eb999b1d261970ca3a44ffa8511fced5",
    ),
    (
        3,
        0,
        65696,
        "3c1127710b7de5b328e756205d869eed39099ec28e921e7d66ce2eed93eb4cb3",
    ),
    (
        7,
        1,
        4342520,
        "dd29abc48652a0cac74c2efac773a4a32d1584497702fb5730596ab781806aaf",
    ),
    (
        7,
        0,
        65696,
        "38721927d9c54f17b0f19f25dc686c2c9136930d327432ce9c88afc3fcd4e714",
    ),
    (
        3,
        1,
        4342520,
        "712eeb3843ccedd5f698c860f91a79067b9ae51d0079656184fa03a932e12589",
    ),
    (
        3,
        0,
        65696,
        "d6bb9f81683324b75198c6b03f90d7b55b678fcef7a2cd59e2ff94f3d39a1b63",
    ),
    (
        7,
        1,
        4342520,
        "d2273c0d326066404acbcb43925412dbe4212afbdbc14593f0b45f10e81a15cf",
    ),
    (
        7,
        0,
        65696,
        "d6bb9f81683324b75198c6b03f90d7b55b678fcef7a2cd59e2ff94f3d39a1b63",
    ),
];
#[doc(hidden)]
pub fn workstation_qsa() -> Result<()> {
    use crate::context::Kv;
    const POINTS: [usize; 23] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 2050, 2051,
        2052, 2053,
    ];
    let invalid = || Error::option("stdin", "unknown QSA input");
    let mut reader = std::io::stdin().lock();
    let mut header = [0; 2];
    reader.read_exact(&mut header).map_err(|_| invalid())?;
    let mut input = Vec::new();
    reader
        .take(4342521)
        .read_to_end(&mut input)
        .map_err(|_| invalid())?;
    let pin = hex(&hash(&input));
    let [layer, code] = header;
    if !QSA_INPUTS.contains(&(layer, code, input.len(), pin.as_str())) {
        return Err(invalid());
    }
    let i = layer as usize;
    let engine = load()?;
    let mut out = std::io::stdout().lock();
    let mut receipt =
        json!({"model":engine.model_id(),"layout":engine.layout,"input":pin,"layer":i});
    if code == 1 {
        let words: Vec<_> = input
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect();
        let frames = engine.graph.isolated_qsa(i, &POINTS, &words)?;
        for frame in &frames {
            writeln!(out, "LFQSA:{frame}").map_err(Error::write)?;
        }
        receipt["mode"] = json!("isolated");
        receipt["processed"] = json!(frames.len());
    } else {
        let mut state = Kv::default();
        let mut mask = Vec::new();
        for (pos, word) in input.as_chunks::<32>().0.iter().enumerate() {
            let n = pos + 1;
            let x = std::array::from_fn(|j| f32::from_le_bytes(word.as_chunks::<4>().0[j]));
            let (rows, detail) = engine
                .graph
                .probe_qsa(i, &x, &mut state, POINTS.contains(&n))?;
            if rows.len() != (n / 4).min(512) * 4 + n % 4
                || rows.windows(2).any(|w| w[0] >= w[1])
                || rows.iter().any(|&r| r >= n)
            {
                return Err(Error::compute("noncausal QSA selection"));
            }
            let offset = mask.len();
            mask.resize(offset + n, 0u8);
            for &r in &rows {
                mask[offset + r] = 1;
            }
            if let Some(d) = detail {
                writeln!(
                    out,
                    "LFQSA:{}",
                    json!({"n":n,"layer":i,"rows":rows,"detail":d})
                )
                .map_err(Error::write)?;
            }
        }
        state.validate_at(2053)?;
        receipt["processed"] = json!(2053);
        receipt["mode"] = json!("chain");
        receipt["mask"] = json!(hex(&hash(&mask)));
    }
    writeln!(out, "LFQEND:{receipt}").map_err(Error::write)
}
#[doc(hidden)]
pub fn workstation_moe() -> Result<()> {
    let (data, pin) = packet(5065482)?;
    if !matches!(
        (data.len(), pin.as_str()),
        (
            9829,
            "90af30da651db8ff122b2dc1ec450afa398c0690cd1a869b6f65525ff8a32d49"
        ) | (
            5065359,
            "5ef49c04d7763adf98b11be2658dfcfc984522cd768f195509a36d8be84bb1a1"
        ) | (
            5065482,
            "91988522e8017d43f4d0da8ce54cd8388068c92e0866fcba0d6b57a4d61d04fe"
        )
    ) {
        return Err(Error::option("stdin", "unknown moe input"));
    }
    let engine = load()?;
    let cases = engine.graph.moe_stations(&data)?;
    let mut report = json!({"cases":cases});
    report["receipt"] = json!({"model":engine.model_id(),"layout":engine.layout,"input":pin});
    writeln!(std::io::stdout().lock(), "LFMOE1:{report}").map_err(Error::write)
}
#[doc(hidden)]
pub fn workstation_ple() -> Result<()> {
    let (data, pin) = packet(98260)?;
    if !matches!(
        (data.len(), pin.as_str()),
        (
            2837,
            "381d59a579311a8874e55e53e7d79acadd567c7dd0ba649bc90943ab379ddf50"
        ) | (
            2837,
            "67aa7dbed22026f2666704949372917556562b9b1648140d609e2455dee104aa"
        ) | (
            2837,
            "9e70eb0a11ff841b9edf2fce86fb9f2b623e18d6c59dc12c44d37d477264df18"
        ) | (
            2837,
            "fa9bc74ac7a35a32cf8304c3c265eb18572b75ceab53ee9d81b14d01ed78b016"
        ) | (
            2838,
            "bbe3b7bfb654c061310862d2f168df61f38edc3a7476fe68ae8da07ed253f64a"
        ) | (
            6888,
            "1a9a1c4dc3e4a0d0053bebc3dc6fb8af7e5091e28661388a13f9f7cb6b044eee"
        ) | (
            6888,
            "1eeef18ac3ff0a61cccb3061c50d2c0e576db122b13e6fd98b5371145148f30e"
        ) | (
            6888,
            "85bd00e3084c570e5740262793842c0c02b1889c518bfadb4ab0ec40d2a177e3"
        ) | (
            6888,
            "c188c66d58628462375b95dad1fe103d1131427a255d2705566caa4a3f256987"
        ) | (
            6889,
            "1a7792630102f1d4c3b9dbec0b7a4b833962f4b309835542d4c37ea1fffe6727"
        ) | (
            94205,
            "f661fc78b2e9a74065c3f2275308278dccc538e9118a0a2e9e4c345dd4f3b61f"
        ) | (
            98260,
            "7c64011e6c2856e506bcc02848333d5c22afd3c225ba7b40a0de68897399f4c4"
        )
    ) {
        return Err(Error::option("stdin", "unknown ple input"));
    }
    let mut engine = load()?;
    let mut report = engine.graph.ple_stream(&data)?;
    report["receipt"] = json!({"model":engine.model_id(),"layout":engine.layout,"input":pin});
    writeln!(std::io::stdout().lock(), "LFPLE1:{report}").map_err(Error::write)
}
#[doc(hidden)]
pub fn workstation_head() -> Result<()> {
    use super::{q8_lab::floats, sampler::argmax};
    use crate::model::profiles::STOPS;
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Inputs {
        mode: String,
        x: Vec<[f32; 32]>,
        hidden: Vec<[f32; 8]>,
    }
    let (bytes, pin) = packet(3993)?;
    let invalid = || Error::option("stdin", "unknown LM head input");
    let expected = match pin.as_str() {
        "8234f50e86da9bfcbdf40f490b3d9a802816e580ba2c0cf183eec40b3c3a5ea7" => "isolated",
        "25f45639a468fbc0b2bb95d1aee0ef95d1ba96f2294aead318247e7e9d74b369" => "chain",
        "f0b31bf4ff73a9c2ab098e640d806a6b40cb8e7c70a5902d173cc73116326ed6" => "embedding",
        "a85ff2799ea8f7f6046d99ef57fc8eb59a627a0b2fbcfd151626cc68e4106a19" => "previous",
        _ => return Err(invalid()),
    };
    let Inputs { mode, x, hidden } = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
    let isolated = mode == "isolated";
    if mode != expected || (x.len(), hidden.len()) != if isolated { (0, 9) } else { (9, 0) } {
        return Err(invalid());
    }
    let mut e = load()?;
    if mode == "embedding" {
        e.graph.substitute_embedding();
    }
    let mut out = std::io::stdout().lock();
    for row in 0..9 {
        let source = if mode == "previous" && row == 3 {
            2
        } else {
            row
        };
        let (h, logits) = if isolated {
            (hidden[source], e.graph.isolated_head(&hidden[source])?)
        } else {
            let mut trace = crate::RowTrace::default();
            let scores = e.graph.project(&x[source], Some(&mut trace))?;
            (trace.hidden, scores)
        };
        let (id, score) = argmax(&logits)?;
        writeln!(out,"LFHEAD1:{}",json!({"row":row,"hidden":h,"id":id,"score":score,"eos":STOPS.contains(&id),"stop_scores":STOPS.map(|i|logits[i as usize]),"logits":floats(&logits)})).map_err(Error::write)?;
    }
    writeln!(
        out,
        "LFHEADEND:{}",
        json!({"model":e.model_id(),"layout":e.layout,"input":pin,"mode":mode,"stops":STOPS})
    )
    .map_err(Error::write)
}
#[doc(hidden)]
pub fn workstation_stops() -> Result<()> {
    use super::{executor::Request, state_stream::payload};
    use crate::{
        context::Sequence,
        model::profiles::{STOPS, VOCAB},
    };
    let (data, pin) = packet(11)?;
    if data != b"LF-STOPS-V1" {
        return Err(Error::option("stdin", "unknown stop schedule"));
    }
    let engine = load()?;
    let ids: Vec<_> = (0..32).map(|i| 42 + 17 * i).collect();
    let mut cases = Vec::new();
    for (step, id) in std::iter::once((0, 0)).chain(
        STOPS
            .into_iter()
            .flat_map(|id| [1, 4, 8].map(|step| (step, id))),
    ) {
        let g = if step == 0 {
            engine.generate(Request::new(&ids, 8))?
        } else {
            engine.fixed_stop(&ids, step, id)?
        };
        cases.push(json!({"step":step,"id":id,"tokens":g.generated_ids,"predictions":g.predictions,"stop":g.stop_reason,"processed":g.processed,"forwards":g.forwards}));
    }
    let mut bad = load()?;
    let mut state = Sequence::default();
    let initial = state.commit_span(0, 1, |s| {
        let x = engine.graph.row(42, s, None)?;
        engine.graph.project(&x, None)
    })?;
    let before = payload(&state, &initial)?;
    let history = state.state.ple.clone().advance(42);
    bad.graph.test_head()[(VOCAB - 1) * 8..].fill(f32::MAX);
    let err = state
        .commit_span(1, 2, |s| {
            bad.graph.row(59, s, None)?;
            bad.graph.row(76, s, None)?;
            bad.graph.project(&[1.; 32], None)
        })
        .err()
        .ok_or_else(|| Error::compute("accepted head overflow"))?;
    let restored = payload(&state, &initial)?;
    if err.code != "NONFINITE"
        || !err.reason.contains("248319")
        || state.position != 1
        || before != restored
        || history != state.state.ple.clone().advance(42)
    {
        return Err(Error::compute("head rollback failure"));
    }
    let retry = state.commit_span(1, 2, |s| {
        engine.graph.row(59, s, None)?;
        let x = engine.graph.row(76, s, None)?;
        engine.graph.project(&x, None)
    })?;
    let mut cold = Sequence::default();
    let mut x = [0.; 32];
    for id in [42, 59, 76] {
        x = engine.graph.row(id, &mut cold, None)?;
    }
    let a = payload(&state, &retry)?;
    let b = payload(&cold, &engine.graph.project(&x, None)?)?;
    if a != b
        || state.position != 3
        || state.state.ple.clone().advance(42) != cold.state.ple.clone().advance(42)
    {
        return Err(Error::compute("head retry failure"));
    }
    let proof = json!({"model":engine.model_id(),"layout":engine.layout,"input":pin,"cases":cases,"error":err.code,"reason":err.reason,"before":hex(&hash(&before)),"restored":hex(&hash(&restored)),"retry":hex(&hash(&a)),"cold":hex(&hash(&b)),"position":state.position});
    writeln!(std::io::stdout().lock(), "{proof}").map_err(Error::write)
}
