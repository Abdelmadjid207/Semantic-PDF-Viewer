import http from 'http';
import { spawn } from 'child_process';
import path from 'path';
import { fileURLToPath } from 'url';
import fetch from 'node-fetch';
import fs from 'fs';

// --- Paths setup ---
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FLASK_SCRIPT = path.join(__dirname, 'core.py');
const FLASK_URL = 'http://127.0.0.1:5000';
const PUBLIC_DIR = path.join(__dirname, 'public');

// --- Local cache for processed sentences ---
let sentenceCache = [];

// --- Start Flask server ---
function startFlaskServer() {
  console.log('🚀 Starting Flask server...');
  const flaskProcess = spawn('python', [FLASK_SCRIPT]);

  flaskProcess.stdout.on('data', data => console.log(`[FLASK] ${data.toString().trim()}`));
  flaskProcess.stderr.on('data', data => console.error(`[FLASK ERROR] ${data.toString().trim()}`));
  flaskProcess.on('close', code => console.log(`⚙️ Flask process exited with code ${code}`));
}

startFlaskServer();
setTimeout(() => console.log('✅ Flask should be ready to accept requests.'), 4000);

// --- Serve static files ---
function serveStaticFile(filePath, res) {
  const ext = path.extname(filePath).toLowerCase();
  const contentType = {
    '.html': 'text/html',
    '.css': 'text/css',
    '.js': 'application/javascript',
    '.json': 'application/json'
  }[ext] || 'text/plain';

  fs.readFile(filePath, (err, content) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end('404 Not Found');
    } else {
      res.writeHead(200, { 'Content-Type': contentType });
      res.end(content);
    }
  });
}

// --- Create HTTP server ---
const server = http.createServer(async (req, res) => {
  const pathname = req.url;

  // --- GET routes ---
  if (req.method === 'GET') {
    // status proxy
    if (pathname === '/api/status') {
      try {
        const flaskRes = await fetch(`${FLASK_URL}/status`);
        const data = await flaskRes.json();
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify(data));
      } catch (err) {
        console.warn('⚠️ Error fetching status from Flask:', err.message || err);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ model_loaded: false, embedding_progress: 0 }));
      }
    }

    // serve upload page as '/'
    if (pathname === '/' || pathname === '/upload.html') {
      return serveStaticFile(path.join(PUBLIC_DIR, 'upload.html'), res);
    }

    // serve view page
    if (pathname === '/view.html' || pathname === '/view') {
      return serveStaticFile(path.join(PUBLIC_DIR, 'view.html'), res);
    }

    // serve static assets
    const filePath = path.join(PUBLIC_DIR, pathname);
    if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
      return serveStaticFile(filePath, res);
    }

    // API: return cached sentences (for view.html)
    if (pathname === '/api/pdftext') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      return res.end(JSON.stringify({ sentences: sentenceCache || [] }));
    }

    res.writeHead(404, { 'Content-Type': 'application/json' });
    return res.end(JSON.stringify({ error: 'Not found' }));
  }

  // --- POST routes ---
  if (req.method === 'POST') {
    // Upload handling (multipart/form-data)
    if (pathname === '/api/sendpdf') {
      const contentType = req.headers['content-type'] || '';
      if (!contentType.includes('multipart/form-data')) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ error: 'Invalid content type' }));
      }

      const boundaryMatch = contentType.match(/boundary=(.+)$/);
      if (!boundaryMatch) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ error: 'No boundary in multipart header' }));
      }
      const boundary = boundaryMatch[1];

      const chunks = [];
      req.on('data', (chunk) => chunks.push(chunk));
      req.on('end', async () => {
        try {
          const buffer = Buffer.concat(chunks);
          const parts = buffer.toString().split(`--${boundary}`);
          const filePart = parts.find(p => p.includes('filename='));
          if (!filePart) {
            res.writeHead(400, { 'Content-Type': 'text/plain' });
            return res.end('No PDF uploaded.');
          }

          const start = buffer.indexOf('\r\n\r\n') + 4;
          const end = buffer.lastIndexOf('\r\n--' + boundary + '--');
          const pdfData = buffer.slice(start, end);

          const pdfPath = path.join(__dirname, 'uploaded.pdf');
          fs.writeFileSync(pdfPath, pdfData);
          console.log('📄 PDF saved at', pdfPath);

          // Send to Flask
          try {
            const response = await fetch(`${FLASK_URL}/process_pdf`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ pdf_path: pdfPath })
            });
            const result = await response.json();

            if (result && Array.isArray(result.sentences)) {
              sentenceCache = result.sentences;
              console.log(`✅ Cached ${sentenceCache.length} sentences from Flask.`);
            } else {
              sentenceCache = [];
              console.warn('⚠️ Flask returned no sentences.');
            }
          } catch (err) {
            console.error('❌ Error contacting Flask server:', err);
          }

          // redirect to view
          res.writeHead(302, { Location: '/view.html' });
          return res.end();
        } catch (err) {
          console.error('❌ Error handling PDF upload:', err);
          res.writeHead(500, { 'Content-Type': 'application/json' });
          return res.end(JSON.stringify({ error: 'Internal server error' }));
        }
      });

      return;
    }

    // For other POST endpoints we expect JSON
    let body = '';
    req.on('data', chunk => (body += chunk.toString()));
    req.on('end', async () => {
      try {
        const data = body ? JSON.parse(body) : {};

        // Search (proxy to Flask)
        if (pathname === '/api/search') {
          const flaskRes = await fetch(`${FLASK_URL}/search`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query: data.query })
          });
          const results = await flaskRes.json();

          // Keep original structure: Node maps text if available
          const mappedResults = results.map(r => {
            const match = sentenceCache.find(s => s.id === r.id);
            return {
              id: r.id,
              similarity: r.similarity,
              text: match ? match.text : '[Text unavailable]'
            };
          });

          res.writeHead(200, { 'Content-Type': 'application/json' });
          return res.end(JSON.stringify(mappedResults));
        }

        // Summarize (proxy to Flask)
        if (pathname === '/api/summarize') {
          const flaskRes = await fetch(`${FLASK_URL}/summarize`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: data.text, language: data.language, format: data.format })
          });
          const result = await flaskRes.json();
          res.writeHead(200, { 'Content-Type': 'application/json' });
          return res.end(JSON.stringify(result));
        }

        res.writeHead(404, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ error: 'Route not found' }));
      } catch (err) {
        console.error('❌ Error processing request:', err);
        res.writeHead(500, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ error: 'Internal server error' }));
      }
    });

    return;
  }

  // unsupported methods
  res.writeHead(405, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify({ error: 'Method not allowed' }));
});

// --- Start Node server ---
const PORT = 3000;
server.listen(PORT, () => {
  console.log(`🟢 Node server running at http://localhost:${PORT}`);
});
