import React, { useState, useEffect, useRef } from 'react';
import Webcam from 'react-webcam';
import * as ort from 'onnxruntime-web';
import { preprocess, renderBoxes, non_max_suppression } from './utils/yolo';
import './App.css';

// Configure ONNX Runtime Web to look for WASM files in the public directory (root)
// Using CDN is often more stable for dev environments to avoid bundler/public asset conflicts with workers
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/";


const App = () => {
  const [loading, setLoading] = useState({ state: true, text: "Loading Model..." });
  const [errorMsg, setErrorMsg] = useState(null); // New state for error
  const [model, setModel] = useState(null);
  const [labels, setLabels] = useState([]);

  const webcamRef = useRef(null);
  const canvasRef = useRef(null);
  const requestRef = useRef(null);

  // Load Model & Labels
  useEffect(() => {
    const loadResources = async () => {
      try {
        // Load Labels
        const labelsResponse = await fetch('/model/labels.txt');
        const labelsText = await labelsResponse.text();
        const labelsArray = labelsText.split('\n').map(l => l.trim()).filter(l => l);
        setLabels(labelsArray);

        // Load ONNX Model
        // IMPORTANT: YOLOv8 usually expects 640x640. adjusting if needed based on model metadata if possible, but hardcoding 640 is standard.
        const session = await ort.InferenceSession.create('/model/best.onnx', {
          executionProviders: ['wasm'],
        });
        setModel(session);
        setLoading({ state: false, text: "Model Loaded" });
      } catch (e) {
        console.error(e);
        setErrorMsg(e.message);
        setLoading({ state: false, text: "Error Loading Model" });
      }
    };
    loadResources();
  }, []);

  // Inference Loop
  useEffect(() => {
    if (model && !loading.state) {
      const detectFrame = async () => {
        if (webcamRef.current && webcamRef.current.video && webcamRef.current.video.readyState === 4) {
          const video = webcamRef.current.video;
          const canvas = canvasRef.current;

          // Ensure canvas matches video size
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }

          const modelInputShape = [640, 640];
          const [input, xRatio, yRatio, mode] = preprocess(video, modelInputShape[0], modelInputShape[1]);

          // Update mode in UI (Optional: better to use Ref or Throttle to avoid re-renders)
          // For now, let's just log it or pass to processOutput if needed to draw on canvas
          // canvasRef.current.dataset.mode = mode;

          let outputTensor;
          let startTime = performance.now();

          try {
            const feeds = { images: input }; // 'images' is the standard input name for YOLOv8
            const results = await model.run(feeds);
            const outputName = model.outputNames[0];
            outputTensor = results[outputName];
          } catch (e) {
            // Try 'input' if 'images' fails
            try {
              const feeds = { input: input };
              const results = await model.run(feeds);
              const outputName = model.outputNames[0];
              outputTensor = results[outputName];
            } catch (err) {
              console.error("Inference Error:", err);
              requestRef.current = requestAnimationFrame(detectFrame);
              return;
            }
          }

          // Debugging keys
          console.log("Output Shape:", outputTensor.dims);

          const inferenceTime = performance.now() - startTime;
          console.log("Inference time:", inferenceTime.toFixed(2), "ms");
          // outputTensor usually: [1, 11, 8400]
          // processOutput(outputTensor, canvas, xRatio, yRatio);

          // Process Output
          // Output shape [1, 4+num_classes, 8400]
          // We need to transpose logic here essentially
          processOutput(outputTensor, canvas, xRatio, yRatio, mode);

          input.dispose(); // Free memory
        }
        requestRef.current = requestAnimationFrame(detectFrame);
      };

      requestRef.current = requestAnimationFrame(detectFrame);
    }

    return () => {
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
    };
  }, [model, loading]);


  const processOutput = (output, canvas, xRatio, yRatio, mode) => {
    // Parsing user's specific model output
    // Assuming standard YOLOv8: [1, 4+nc, 8400]
    // float32 array in row-major
    const data = output.data;
    const [batch, channels, anchors] = output.dims; // e.g. [1, 11, 8400]

    // Debug output structure
    console.log(`Dims: ${output.dims}, xRatio: ${xRatio}, yRatio: ${yRatio}`);

    // We expect channels = 4 (box) + 7 (classes) = 11

    const boxes = [];
    const scores = [];
    const classIndices = [];

    // Output shape [1, 11, 8400]
    // data is a Float32Array containing all values flattened.
    // The layout is usually [batch, channels, anchors]
    // So for batch 0, channel c, anchor i, the index is:
    // index = c * anchors + i

    // Loop through anchors
    for (let i = 0; i < anchors; i++) {
      // Find maximum score among classes
      let maxScore = 0;
      let maxClass = -1;

      // Classes start at index 4 (0,1,2,3 are box coords)
      for (let c = 0; c < channels - 4; c++) {
        const classIdx = c + 4;
        // Access: channel 'classIdx', anchor 'i'
        const score = data[classIdx * anchors + i];

        if (score > maxScore) {
          maxScore = score;
          maxClass = c;
        }
      }

      if (maxScore > 0.45) { // Threshold
        // Extract Box
        // Inspecting values suggestion: If these are < 1, they are normalized (0-1). 
        // Standard YOLOv8 export is pixels (0-640), but if custom behavior or specific export settings were used, it might be normalized.
        // Given the user reports values like 0 and 1, we try scaling by model input size (640).
        let x = data[0 * anchors + i]; // cx
        let y = data[1 * anchors + i]; // cy
        let w = data[2 * anchors + i]; // w
        let h = data[3 * anchors + i]; // h

        // Auto-detect normalized coordinates
        // If the box is extremely small (e.g. width < 1 pixel) while clearly detecting something, it's likely normalized.
        if (w < 1.0 && h < 1.0) {
          x *= 640;
          y *= 640;
          w *= 640;
          h *= 640;
        }

        // Convert Processed Coords (cx, cy, w, h) to Canvas Coords (x1, y1, w, h)
        const x1 = (x - w / 2) * xRatio;
        const y1 = (y - h / 2) * yRatio;
        const boxW = w * xRatio;
        const boxH = h * yRatio;

        // Console log one valid full box to debug
        if (i % 100 === 0) console.log(`Scaled Box: ${x.toFixed(1)},${y.toFixed(1)},${w.toFixed(1)},${h.toFixed(1)}`);

        boxes.push([x1, y1, boxW, boxH]);
        scores.push(maxScore);
        classIndices.push(maxClass);
      }
    }

    if (boxes.length > 0) {
      console.log(`Detected ${boxes.length} boxes before NMS`);
    }

    // NMS
    const keep = non_max_suppression(boxes, scores, 0.45); // IoU Threshold

    const validBoxes = [];
    const validScores = [];
    const validLabels = [];

    keep.forEach(idx => {
      validBoxes.push(boxes[idx]);
      validScores.push(scores[idx]);
      validLabels.push(classIndices[idx]);
    });

    if (validBoxes.length > 0) {
      console.log("Rendering", validBoxes.length, "boxes");
    }

    renderBoxes(canvas, validBoxes, validLabels, validScores, labels, mode);
  };

  return (
    <div className="App">
      <h1>Sleep Detection AI</h1>

      {errorMsg && (
        <div className="card" style={{ borderColor: 'red' }}>
          <h2 style={{ color: 'red' }}>Error Loading Model</h2>
          <p>{errorMsg}</p>
        </div>
      )}

      {loading.state ? (
        <div className="card">
          <h2>{loading.text}</h2>
          <div className="loader"></div>
        </div>
      ) : (
        <div className="inference-container">
          <div className="webcam-container">
            <Webcam
              ref={webcamRef}
              audio={false}
              screenshotFormat="image/jpeg"
              videoConstraints={{
                width: 640,
                height: 480,
                facingMode: "user"
              }}
              style={{ width: '100%', height: '100%' }}
            />
            <canvas
              ref={canvasRef}
              className="overlay"
            />
          </div>

          <div className="status-panel">
            <div className="status-item">Model: <strong>YOLOv8n (Best)</strong></div>
            <div className="status-item">Classes: <strong>{labels.length}</strong></div>
            <div className="status-item">Inference: <strong>Browser (WASM)</strong></div>
          </div>
        </div>
      )}

      {!loading.state && (
        <p className="description">
          Real-time drowsiness detection running locally in your browser.
        </p>
      )}
    </div>
  );
}

export default App;
