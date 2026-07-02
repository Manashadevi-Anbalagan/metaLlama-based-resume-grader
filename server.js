const express = require('express');
const mongoose = require('mongoose');
const cors = require('cors');
const multer = require('multer');
const pdf = require('pdf-parse');
const mammoth = require('mammoth');
const bcrypt = require('bcryptjs');
const { pipeline } = require('@xenova/transformers');
const JSZip = require('jszip');

const app = express();
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 50 * 1024 * 1024 } });

app.use(express.json());
app.use(cors());

mongoose.connect("mongodb://127.0.0.1:27017/resumeiq_final").then(() => console.log("💎 Database Connected"));

const User = mongoose.model('User', new mongoose.Schema({
    username: { type: String, unique: true, required: true },
    password: { type: String, required: true },
    name: String
}));

const Analysis = mongoose.model('Analysis', new mongoose.Schema({
    userId: String,
    results: Array,
    timestamp: { type: Date, default: Date.now }
}));

let extractor;
const getAI = async () => {
    if (!extractor) extractor = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
    return extractor;
};

async function extractText(file) {
    try {
        if (file.mimetype === 'application/pdf') return (await pdf(file.buffer)).text;
        if (file.mimetype.includes('word') || file.originalname.endsWith('.docx')) {
            return (await mammoth.extractRawText({ buffer: file.buffer })).value;
        }
        return file.buffer.toString('utf8');
    } catch (e) { return ""; }
}

const cosineSim = (v1, v2) => {
    let dot = 0, m1 = 0, m2 = 0;
    for (let i = 0; i < v1.length; i++) {
        dot += v1[i] * v2[i];
        m1 += v1[i] * v1[i]; m2 += v2[i] * v2[i];
    }
    return dot / (Math.sqrt(m1) * Math.sqrt(m2));
};

function getKeywordScore(jd, res) {
    const s1 = new Set(jd.toLowerCase().match(/\b(\w{3,})\b/g) || []);
    const s2 = new Set(res.toLowerCase().match(/\b(\w{3,})\b/g) || []);
    return s1.size === 0 ? 0 : new Set([...s1].filter(x => s2.has(x))).size / s1.size;
}

app.post('/api/analyze-batch', upload.fields([{ name: 'jds' }, { name: 'resumes' }]), async (req, res) => {
    try {
        const model = await getAI();
        const topCount = parseInt(req.body.topCount) || 0;
        const jdData = await Promise.all((req.files['jds']||[]).map(async f => ({ n: f.originalname, t: await extractText(f) })));
        const rawResData = await Promise.all((req.files['resumes']||[]).map(async f => ({ n: f.originalname, t: await extractText(f) })));

        const validResumes = [];
        for (let i = 0; i < rawResData.length; i += 20) {
            const chunk = await Promise.all(rawResData.slice(i, i + 20).map(async r => {
                if (!r.t) return null;
                const emb = await model(r.t.substring(0, 8000), { pooling: 'mean', normalize: true });
                return { n: r.n, t: r.t, v: emb.data };
            }));
            validResumes.push(...chunk.filter(x => x));
        }

        const jdVectors = await Promise.all(jdData.map(async jd => {
            const emb = await model(jd.t, { pooling: 'mean', normalize: true });
            return { n: jd.n, t: jd.t, v: emb.data };
        }));

        const finalResults = jdVectors.map(jd => {
            let rankings = validResumes.map(res => ({
                resumeName: res.n,
                score: Math.min(Math.round(((cosineSim(jd.v, res.v)*0.4) + (getKeywordScore(jd.t, res.t)*0.6))*135), 100)
            })).sort((a,b) => b.score - a.score);
            if (topCount > 0) rankings = rankings.slice(0, topCount);
            return { jdName: jd.n, rankings };
        });

        const saved = await Analysis.create({ userId: req.body.userId, results: finalResults });
        res.json(saved);
    } catch (e) { console.error("ANALYZE ERROR:", e); res.status(500).json({ error: e.message }); }
});

app.post('/api/auth/signup', async (req, res) => {
    const hashed = await bcrypt.hash(req.body.password, 10);
    const user = await User.create({ ...req.body, password: hashed });
    res.json({ user });
});

app.post('/api/auth/login', async (req, res) => {
    const user = await User.findOne({ username: req.body.username });
    if (user && await bcrypt.compare(req.body.password, user.password)) res.json({ user });
    else res.status(401).send("Invalid");
});

app.get('/api/export-csv/:id', async (req, res) => {
    const analysis = await Analysis.findById(req.params.id);
    const zip = new JSZip();
    analysis.results.forEach(jd => {
        const safeName = jd.jdName.replace(/\.[^/.]+$/, '').replace(/[^a-z0-9_\-\.]/gi, '_');
        let rows = ["ROLE,CANDIDATE,SCORE"];
        jd.rankings.forEach(r => rows.push(`${jd.jdName},${r.resumeName},${r.score}%`));
        zip.file(`${safeName}.csv`, '\uFEFF' + rows.join("\n"));
    });
    const zipBuffer = await zip.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE' });
    res.setHeader('Content-Disposition', `attachment; filename=Report.zip`);
    res.setHeader('Content-Type', 'application/zip');
    res.send(zipBuffer);
});

app.get('/api/history/:uid', async (req, res) => {
    res.json(await Analysis.find({ userId: req.params.uid }).sort({ timestamp: -1 }));
});

app.listen(5000, () => console.log("🚀 Server on 5000"));