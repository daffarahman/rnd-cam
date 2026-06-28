import fs from 'fs';
import https from 'https';
import path from 'path';

// Helper to download a file returning a promise
function downloadFile(url, dest) {
  return new Promise((resolve, reject) => {
    console.log(`Downloading ${path.basename(dest)}...`);
    const file = fs.createWriteStream(dest);
    
    https.get(url, (response) => {
      if (response.statusCode !== 200) {
        file.close();
        fs.unlink(dest, () => {});
        reject(new Error(`Failed to download ${path.basename(dest)}: HTTP ${response.statusCode}`));
        return;
      }
      
      response.pipe(file);
      
      file.on('finish', () => {
        file.close();
        console.log(`Successfully downloaded ${path.basename(dest)}`);
        resolve();
      });
    }).on('error', (err) => {
      file.close();
      fs.unlink(dest, () => {});
      reject(err);
    });
  });
}

async function main() {
  // 1. Copy WASM files from node_modules
  const wasmSrcDir = path.join(process.cwd(), 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
  const wasmDestDir = path.join(process.cwd(), 'public', 'wasm');

  console.log('Copying WASM files...');
  if (!fs.existsSync(wasmDestDir)) {
    fs.mkdirSync(wasmDestDir, { recursive: true });
  }

  try {
    fs.readdirSync(wasmSrcDir).forEach(file => {
      const src = path.join(wasmSrcDir, file);
      const dest = path.join(wasmDestDir, file);
      fs.copyFileSync(src, dest);
    });
    console.log('WASM files copied to public/wasm successfully.');
  } catch (err) {
    console.error('Error copying WASM files:', err.message);
  }

  // 2. Download models
  const models = [
    {
      url: 'https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task',
      dest: path.join(process.cwd(), 'public', 'gesture_recognizer.task')
    },
    {
      url: 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite',
      dest: path.join(process.cwd(), 'public', 'blaze_face_short_range.tflite')
    }
  ];

  try {
    await Promise.all(models.map(m => downloadFile(m.url, m.dest)));
    console.log('All assets set up successfully!');
  } catch (err) {
    console.error('Error setting up assets:', err.message);
    process.exit(1);
  }
}

main();
