import { Tensor } from 'onnxruntime-web';
import { preprocessor } from './preprocessor';

/**
 * Preprocess image for YOLOv8 model
 * @param {HTMLImageElement | HTMLVideoElement} source 
 * @param {number} modelWidth 
 * @param {number} modelHeight 
 * @returns {[Tensor, number, number, string]} tensor, xRatio, yRatio, mode
 */
export const preprocess = (source, modelWidth, modelHeight) => {
    const matC3 = [0, 0, 0]; // filler
    const input = new Float32Array(modelWidth * modelHeight * 3);

    // Create an offscreen canvas to resize the image
    const canvas = document.createElement('canvas');
    canvas.width = modelWidth;
    canvas.height = modelHeight;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });

    // Draw resized image
    ctx.drawImage(source, 0, 0, modelWidth, modelHeight);

    // --- NEW: Apply Advanced Preprocessing (Gamma/Sharpen/etc) ---
    const mode = preprocessor.process(ctx, modelWidth, modelHeight);
    // -------------------------------------------------------------

    const data = ctx.getImageData(0, 0, modelWidth, modelHeight).data;

    // HWC to CHW and normalize [0, 255] -> [0, 1]
    for (let i = 0; i < modelWidth * modelHeight; i++) {
        input[i] = data[i * 4] / 255.0; // R
        input[i + modelWidth * modelHeight] = data[i * 4 + 1] / 255.0; // G
        input[i + modelWidth * modelHeight * 2] = data[i * 4 + 2] / 255.0; // B
    }

    const tensor = new Tensor("float32", input, [1, 3, modelWidth, modelHeight]);

    // Use videoWidth/videoHeight for video elements, fallback to width/height for images
    const srcWidth = source.videoWidth || source.width;
    const srcHeight = source.videoHeight || source.height;

    const xRatio = srcWidth / modelWidth;
    const yRatio = srcHeight / modelHeight;

    return [tensor, xRatio, yRatio, mode];
};

/**
 * Render bounding boxes
 * @param {HTMLCanvasElement} canvas 
 * @param {Array} boxes 
 * @param {Array} labels 
 * @param {Array} scores 
 * @param {Array} class_indices
 * @param {Array} classNames 
 * @param {string} mode
 */
export const renderBoxes = (canvas, boxes, labels, scores, classNames, mode) => {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height); // clean canvas

    // Font setup
    const font = "18px sans-serif";
    ctx.font = font;
    ctx.textBaseline = "top";

    boxes.forEach((box, i) => {
        const x1 = box[0];
        const y1 = box[1];
        const w = box[2];
        const h = box[3];
        const score = scores[i];
        const label = labels[i];
        const className = classNames[label];

        // Design Colors
        const colors = {
            0: "#00FF00", // awake - Green
            1: "#FFA500", // distracted - Orange
            2: "#FF0000", // drowsy - Red
            3: "#FFFF00", // head drop - Yellow
            4: "#00FFFF", // phone - Cyan
            5: "#800080", // smoking - Purple
            6: "#FF69B4"  // yawn - Pink
        };
        const color = colors[label] || "#FFFFFF";

        // Draw box
        console.log(`Drawing box: ${className} at [${x1.toFixed(0)}, ${y1.toFixed(0)}, ${w.toFixed(0)}, ${h.toFixed(0)}]`);
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, w, h);

        // Draw Background for text
        ctx.fillStyle = color;
        const text = `${className} - ${(score * 100).toFixed(1)}%`;
        const textWidth = ctx.measureText(text).width;
        const textHeight = parseInt(font, 10);
        ctx.fillRect(x1 - 1, y1 - (textHeight + 4), textWidth + 4, textHeight + 4);

        // Draw Text
        ctx.fillStyle = "#000000";
        ctx.fillText(text, x1 + 1, y1 - textHeight - 2);
    });

    if (mode) {
        ctx.fillStyle = "rgba(0, 0, 0, 0.7)";
        ctx.fillRect(10, 10, 200, 30);
        ctx.fillStyle = "#00FF00";
        ctx.font = "16px monospace";
        ctx.fillText(`Mode: ${mode}`, 20, 30); // Adjusted y-coordinate for better visibility
    }
};

/**
 * Non-Maximum Suppression (NMS)
 * Filters out overlapping boxes with lower scores.
 */
// A simple NMS implementation or using a library logic
// Since we are doing it manually, here is a standard efficient NMS:
export const non_max_suppression = (boxes, scores, iou_thresh) => {
    // boxes: [x_min, y_min, x_max, y_max]
    const indices = Array.from(scores.keys());
    indices.sort((a, b) => scores[b] - scores[a]);

    const keep = [];
    while (indices.length > 0) {
        const current = indices.shift();
        keep.push(current);

        const current_box = boxes[current];
        const new_indices = [];

        indices.forEach(index => {
            if (iou(current_box, boxes[index]) < iou_thresh) {
                new_indices.push(index);
            }
        });
        indices.length = 0; // Clear array
        indices.push(...new_indices);
    }
    return keep;
}

const iou = (box1, box2) => {
    const [x1_min, y1_min, w1, h1] = box1;
    const [x2_min, y2_min, w2, h2] = box2;

    // Convert to x_max, y_max
    const x1_max = x1_min + w1;
    const y1_max = y1_min + h1;
    const x2_max = x2_min + w2;
    const y2_max = y2_min + h2;

    const x_inter_min = Math.max(x1_min, x2_min);
    const y_inter_min = Math.max(y1_min, y2_min);
    const x_inter_max = Math.min(x1_max, x2_max);
    const y_inter_max = Math.min(y1_max, y2_max);

    if (x_inter_max < x_inter_min || y_inter_max < y_inter_min) {
        return 0;
    }

    const inter_area = (x_inter_max - x_inter_min) * (y_inter_max - y_inter_min);
    const box1_area = w1 * h1;
    const box2_area = w2 * h2;

    return inter_area / (box1_area + box2_area - inter_area);
}
