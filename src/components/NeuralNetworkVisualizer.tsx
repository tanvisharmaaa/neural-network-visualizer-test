import React, { useState, useEffect, useRef } from "react";
import * as tf from "@tensorflow/tfjs";
import NetworkControls from "./NetworkControls";
import NetworkGraph from "./NetworkGraph";
import LossChart from "./LossChart";
import DatasetSelector from "./DatasetSelector";
import WeightChanges, { type WeightSnapshot } from "./WeightChanges";
import iris from "../datasets/iris.json";

type PlaybackPhase = "idle" | "fit" | "forward" | "backward" | "complete" | "stopped";

const playbackMessages: Record<PlaybackPhase, [string, string]> = {
  idle: ["Ready to train", "Start training to follow a sample through the network, then see which weights changed."],
  fit: ["Training the epoch", "The model processes training batches and records the weights before and after the epoch."],
  forward: ["Forward pass", "Green pulses follow one sample from inputs to outputs using the weights from the start of the epoch."],
  backward: ["Backward replay", "Red pulses move from output toward input. As they arrive, the table reveals the weights recorded at the end of the epoch."],
  complete: ["Replay complete", "Use the layer selector to inspect the before and after values from the last epoch."],
  stopped: ["Replay stopped", "You can inspect any weights revealed before playback stopped."],
};

interface DebugWeightsDisplayProps {
  debugWeights: string;
  trainingPhase: string;
}
const DebugWeightsDisplay: React.FC<DebugWeightsDisplayProps> = ({
  debugWeights,
  trainingPhase,
}) => {
  let weightsData: number[][][] = [];
  try {
    const weightsStr = debugWeights.split(": ")[1];
    if (weightsStr) {
      weightsData = JSON.parse(weightsStr);
    }
  } catch (error) {
    console.error("Error parsing debug weights:", error);
  }
  return (
    <div className="mt-4 p-4 bg-gray-100 rounded-lg shadow">
      {trainingPhase && (
        <h4 className="text-lg font-semibold text-gray-800 mb-2">
          Training Phase: {trainingPhase}
        </h4>
      )}
      {weightsData.length > 0 ? (
        <div>
          <h4 className="text-lg font-semibold text-gray-800 mb-2">
            Debug Weights
          </h4>
          <div className="overflow-x-auto">
            {weightsData.map((layer, layerIdx) => (
              <div key={layerIdx} className="mb-4">
                <h5 className="text-md font-medium text-gray-700">
                  Layer {layerIdx} → {layerIdx + 1}
                </h5>
                <table className="table-auto border-collapse border border-gray-300 w-full">
                  <thead>
                    <tr className="bg-gray-200">
                      <th className="border border-gray-300 px-2 py-1 text-sm">
                        From
                      </th>
                      {layer[0]?.map((_, toIdx) => (
                        <th
                          key={toIdx}
                          className="border border-gray-300 px-2 py-1 text-sm"
                        >
                          To {toIdx + 1}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {layer.map((row, fromIdx) => (
                      <tr key={fromIdx}>
                        <td className="border border-gray-300 px-2 py-1 text-sm font-medium">
                          Neuron {fromIdx + 1}
                        </td>
                        {row.map((weight, toIdx) => (
                          <td
                            key={toIdx}
                            className="border border-gray-300 px-2 py-1 text-sm text-center"
                          >
                            {typeof weight === "number" && !isNaN(weight)
                              ? weight.toFixed(2)
                              : "N/A"}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <p className="text-gray-600">No weights data available.</p>
      )}
    </div>
  );
};
const NeuralNetworkVisualizer = React.memo(() => {
  const [inputNeurons, setInputNeurons] = useState(4);
  const [hiddenLayers, setHiddenLayers] = useState<number[]>([5]);
  const [outputNeurons, setOutputNeurons] = useState(3);
  const [weights, setWeights] = useState<number[][][]>([]);
  const [biases, setBiases] = useState<number[][]>([]);
  const [activationFunction, setActivationFunction] = useState("sigmoid");
  const [problemType, setProblemType] = useState("Classification");
  const [loss, setLoss] = useState<string | null>(null);
  const [lossHistory, setLossHistory] = useState<
    { loss: number; metric: number; val_loss?: number; val_metric?: number }[]
  >([]);
  const [outputs, setOutputs] = useState<number[]>([]);
  const [currentInputs, setCurrentInputs] = useState<number[]>([]);
  const [pulses, setPulses] = useState<any[]>([]);
  const [displayedConnections, setDisplayedConnections] = useState<Set<string>>(
    new Set()
  );
  const [isTraining, setIsTraining] = useState(false);
  const [isTrained, setIsTrained] = useState(false);
  const [neuronEquations, setNeuronEquations] = useState<Map<string, string>>(
    new Map()
  );
  const [neuronValues, setNeuronValues] = useState<Map<string, number>>(
    new Map()
  );
  const [epochDisplay, setEpochDisplay] = useState(0);
  const [showWeights, setShowWeights] = useState(false);
  const [lineThicknessMode, setLineThicknessMode] = useState<"auto" | "fixed">(
    "auto"
  );
  const [zoomLevel, setZoomLevel] = useState(0.8)
  const [model, setModel] = useState<tf.Sequential | null>(null);
  const [dataset, setDataset] = useState<{
    inputs: number[][];
    outputs: number[][];
   }>(iris);
  const [runNumber, setRunNumber] = useState(0);
  const [featureLabels, setFeatureLabels] = useState(["Sepal length", "Sepal width", "Petal length", "Petal width"]);
  const [debugWeights, setDebugWeights] = useState<string>("");
  const [trainingPhase, setTrainingPhase] = useState<string>("");
  const [displayedWeights, setDisplayedWeights] = useState<Map<string, number>>(
    new Map()
  );
  const [animationSpeed, setAnimationSpeed] = useState(1);
  const [isPaused, setIsPaused] = useState(false);
  const [learningRate, setLearningRate] = useState(0.1);
  const [epochs, setEpochs] = useState(5);
  const [inputMin, setInputMin] = useState<number[]>([]);
  const [inputMax, setInputMax] = useState<number[]>([]);
  const [outputMin, setOutputMin] = useState<number[]>([]);
  const [outputMax, setOutputMax] = useState<number[]>([]);
  const [playbackPhase, setPlaybackPhase] = useState<PlaybackPhase>("idle");
  const [weightSnapshot, setWeightSnapshot] = useState<WeightSnapshot | null>(null);
  const [trainingError, setTrainingError] = useState("");
  const [isDatasetLoading, setIsDatasetLoading] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);
  const trainingInitiated = useRef(false);
  const stopTrainingRef = useRef(false);
  const cancelAnimationRef = useRef(false);
  const pauseResolveRef = useRef<(() => void) | null>(null);
  const animationSpeedRef = useRef(animationSpeed);
  const isPausedRef = useRef(isPaused);
  const trainingStateRef = useRef({
    loss: null as string | null,
    lossHistory: [] as {
      loss: number;
      metric: number;
      val_loss?: number;
      val_metric?: number;
    }[],
    outputs: [] as number[],
  });
  const sessionId = useRef(Date.now().toString());
  useEffect(() => {
    animationSpeedRef.current = animationSpeed;
  }, [animationSpeed]);
  useEffect(() => {
    isPausedRef.current = isPaused;
  }, [isPaused]);
  const initializeZeroWeights = (
    inputNeurons: number,
    hiddenLayers: number[],
    outputNeurons: number
  ) => {
    const layerSizes = [inputNeurons, ...hiddenLayers, outputNeurons];
    const weights: number[][][] = [];
    for (let layerIdx = 0; layerIdx < layerSizes.length - 1; layerIdx++) {
      const fromSize = layerSizes[layerIdx];
      const toSize = layerSizes[layerIdx + 1];
      const layerWeights: number[][] = [];
      for (let fromIdx = 0; fromIdx < fromSize; fromIdx++) {
        const neuronWeights: number[] = Array(toSize).fill(0);
        layerWeights.push(neuronWeights);
      }
      weights.push(layerWeights);
    }
    return weights;
  };
  const initializeZeroBiases = (
    hiddenLayers: number[],
    outputNeurons: number
  ) => {
    const layerSizes = [...hiddenLayers, outputNeurons];
    const biases: number[][] = [];
    for (let layerIdx = 0; layerIdx < layerSizes.length; layerIdx++) {
      const size = layerSizes[layerIdx];
      const layerBiases: number[] = Array(size).fill(0);
      biases.push(layerBiases);
    }
    return biases;
  };
  const getNeuronPositions = () => {
    const layerSizes = [inputNeurons, ...hiddenLayers, outputNeurons];
    const positions: { x: number; y: number }[] = [];
    let neuronIndex = 0;
    layerSizes.forEach((count, layerIdx) => {
      const totalHeight = (count - 1) * 100;
      for (let neuronIdx = 0; neuronIdx < count; neuronIdx++) {
        positions[neuronIndex] = {
          x: layerIdx * 150 + 50,
          y: neuronIdx * 100 - totalHeight / 2 + 50, // Start much closer to top
        };
        neuronIndex++;
      }
    });
    return positions;
  };
  const getNeuronIndex = (layerIdx: number, neuronIdx: number) => {
    const layerSizes = [inputNeurons, ...hiddenLayers, outputNeurons];
    let index = 0;
    for (let i = 0; i < layerIdx; i++) {
      index += layerSizes[i];
    }
    return index + neuronIdx;
  };
  const shuffleData = (
    inputs: number[][],
    outputs: number[][]
  ): { inputs: number[][]; outputs: number[][] } => {
    const indices = Array.from({ length: inputs.length }, (_, i) => i);
    indices.sort(() => Math.random() - 0.5);
    return {
      inputs: indices.map((i) => inputs[i]),
      outputs: indices.map((i) => outputs[i]),
    };
  };
  const normalize = (
    data: number[][],
    min: number[],
    max: number[]
  ): number[][] => {
    return data.map((row) =>
      row.map((val, idx) => {
        const range = max[idx] - min[idx];
        return range === 0 ? 0 : (val - min[idx]) / range;
      })
    );
  };
  const denormalize = (
    data: number[][],
    min: number[],
    max: number[]
  ): number[][] => {
    return data.map((row) =>
      row.map((val, idx) => {
        const range = max[idx] - min[idx];
        return range === 0 ? val : val * range + min[idx];
      })
    );
  };
  const computeMinMax = (
    data: number[][]
  ): { min: number[]; max: number[] } => {
    if (data.length === 0) return { min: [], max: [] };
    const numFeatures = data[0].length;
    const min = Array(numFeatures).fill(Infinity);
    const max = Array(numFeatures).fill(-Infinity);
    data.forEach((row) => {
      row.forEach((val, idx) => {
        if (!isNaN(val)) {
          min[idx] = Math.min(min[idx], val);
          max[idx] = Math.max(max[idx], val);
        }
      });
    });
    return {
      min: min.map((val) => (isFinite(val) ? val : 0)),
      max: max.map((val) => (isFinite(val) ? val : 1)),
    };
  };
  const applyActivation = (z: number, activation: string): number => {
    switch (activation) {
      case "sigmoid":
        return 1 / (1 + Math.exp(-z));
      case "relu":
        return Math.max(0, z);
      case "tanh":
        return Math.tanh(z);
      case "linear":
        return z;
      default:
        return z;
    }
  };
  const computeActivations = (inputs: number[], parsedWeights: number[][][], parsedBiases: number[][]) => {
    const layerSizes = [inputNeurons, ...hiddenLayers, outputNeurons];
    const activations: number[][] = [inputs];
    const neuronValuesMap = new Map<string, number>();
    inputs.forEach((value, idx) => {
      neuronValuesMap.set(`0-${idx}`, value);
    });
    for (let layerIdx = 0; layerIdx < layerSizes.length - 1; layerIdx++) {
      const layerWeights = parsedWeights[layerIdx] as number[][];
      const layerBiases = parsedBiases[layerIdx] as number[];
      const prevActivations = activations[layerIdx];
      const currentZs: number[] = [];
      const currentActivations: number[] = [];
      for (let toIdx = 0; toIdx < layerSizes[layerIdx + 1]; toIdx++) {
        let z = layerBiases[toIdx] || 0;
        for (let fromIdx = 0; fromIdx < layerSizes[layerIdx]; fromIdx++) {
          z +=
            (layerWeights[fromIdx][toIdx] || 0) *
            (prevActivations[fromIdx] || 0);
        }
        currentZs.push(z);
      }
      let layerActivation =
        layerIdx === layerSizes.length - 2
          ? problemType === "Regression"
            ? "linear"
            : outputNeurons > 1
            ? "softmax"
            : "sigmoid"
          : activationFunction;
      if (layerActivation === "softmax") {
        const maxZ = Math.max(...currentZs);
        const exps = currentZs.map((z) => Math.exp(z - maxZ));
        const sumExps = exps.reduce((a, b) => a + b, 0) || 1;
        exps.forEach((exp, idx) => {
          const activation = exp / sumExps;
          currentActivations.push(activation);
          neuronValuesMap.set(`${layerIdx + 1}-${idx}`, activation);
        });
      } else {
        currentZs.forEach((z, idx) => {
          const activation = applyActivation(z, layerActivation);
          currentActivations.push(activation);
          neuronValuesMap.set(`${layerIdx + 1}-${idx}`, activation);
        });
      }
      activations.push(currentActivations);
    }
    return { activations, neuronValuesMap, parsedWeights, parsedBiases };
  };
  const trainModel = async (numEpochs: number) => {
    console.log("trainModel called with numEpochs:", numEpochs);
    console.log("Dataset inputs length:", dataset.inputs.length);
    console.log("Dataset outputs length:", dataset.outputs.length);
    if (dataset.inputs.length === 0 || dataset.outputs.length === 0) {
      alert("Please upload a valid dataset first.");
      return;
    }
    if (dataset.inputs[0].length !== inputNeurons) {
      alert(
        `Dataset inputs have shape [${dataset.inputs.length}, ${dataset.inputs[0].length}], but model expects [null, ${inputNeurons}]. Please reload the dataset.`
      );
      return;
    }
    if (
      dataset.inputs.some((row) => row.some((val) => isNaN(val))) ||
      dataset.outputs.some((row) => row.some((val) => isNaN(val)))
    ) {
      alert("Dataset contains invalid (NaN) values. Please check your data.");
      return;
    }
    if (isTraining && !isPaused) {
      console.log("Training already in progress, skipping...");
      return;
    }
    console.log(
      `Starting trainModel for ${numEpochs} epochs, sessionId: ${sessionId.current}`
    );
    trainingInitiated.current = true;
    setIsTraining(true);
    setIsTrained(true);
    setIsPaused(false);
    stopTrainingRef.current = false;
    cancelAnimationRef.current = false;
    trainingStateRef.current = { loss: null, lossHistory: [], outputs: [] };
    let { inputs, outputs } = shuffleData(dataset.inputs, dataset.outputs);
    const { min: inMin, max: inMax } = computeMinMax(inputs);
    setInputMin(inMin);
    setInputMax(inMax);
    inputs = normalize(inputs, inMin, inMax);
    if (problemType === "Regression") {
      const { min, max } = computeMinMax(outputs);
      setOutputMin(min);
      setOutputMax(max);
      outputs = normalize(outputs, min, max);
    }
    const xs = tf.tensor2d(inputs);
    const ys = tf.tensor2d(outputs);
    if (xs.shape[0] === 0 || ys.shape[0] === 0 || xs.shape[1] === 0) {
      alert(
        "Empty or invalid dataset shape after preprocessing. Please check your selected columns and data."
      );
      xs.dispose();
      ys.dispose();
      return;
    }
    const model = tf.sequential();
    model.add(
      tf.layers.dense({
        inputShape: [inputNeurons],
        units: hiddenLayers[0] || outputNeurons,
        activation: activationFunction as any,
        kernelInitializer: "glorotNormal",
      })
    );
    hiddenLayers
      .slice(1)
      .forEach((units) =>
        model.add(
          tf.layers.dense({
            units,
            activation: activationFunction as any,
            kernelInitializer: "glorotNormal",
          })
        )
      );
    const outputActivation =
      problemType === "Regression"
        ? undefined
        : outputNeurons > 1
        ? "softmax"
        : "sigmoid";
    model.add(
      tf.layers.dense({ units: outputNeurons, activation: outputActivation })
    );
    const optimizer = tf.train.adam(learningRate);
    const lossFunction =
      problemType === "Regression"
        ? "meanSquaredError"
        : outputNeurons > 1
        ? "categoricalCrossentropy"
        : "binaryCrossentropy";
    const metrics = problemType === "Regression" ? [] : ["accuracy"];
    model.compile({ optimizer, loss: lossFunction, metrics });
    setModel(model);
    setLoss(null);
    setWeightSnapshot(null);
    setOutputs([]);
    setLossHistory([]);
    setEpochDisplay(0);
    const validationSplit = dataset.inputs.length >= 10 ? 0.2 : 0;
    if (validationSplit === 0) {
      console.warn(
        "Dataset too small for validation split. No validation metrics will be available."
      );
    }
    try {
      let prevLoss = Infinity;
      const patience = 5;
      let wait = 0;
      for (let epoch = 1; epoch <= numEpochs; epoch++) {
        if (stopTrainingRef.current) {
          console.log("Training stopped by user.");
          break;
        }
        setPlaybackPhase("fit");
        const preTrainWeights = (await Promise.all(
          model
            .getWeights()
            .filter((_, i) => i % 2 === 0)
            .map((w) => w.array())
        )) as number[][][];
        const preTrainBiases = (await Promise.all(
          model
            .getWeights()
            .filter((_, i) => i % 2 !== 0)
            .map((b) => b.array())
        )) as number[][];
        const history = await model.fit(xs, ys, {
          epochs: 1,
          validationSplit,
          verbose: 0,
          batchSize: 32,
          shuffle: true,
        });
        const lossValue =
          typeof history.history.loss?.[0] === "number"
            ? history.history.loss[0]
            : (history.history.loss?.[0] as any)?.dataSync?.()?.[0] ?? 0;
        console.log(`Epoch ${epoch} loss: ${lossValue.toFixed(4)}`);
        const valLossRaw = history.history.val_loss?.[0] ?? undefined;
        const valLoss =
          typeof valLossRaw === "number"
            ? valLossRaw
            : (valLossRaw as any)?.dataSync?.()?.[0] ?? undefined;
        let metricValue: number = 0;
        let valMetric: number | undefined = undefined;
        if (problemType === "Regression") {
          metricValue = Math.sqrt(lossValue);
          if (valLoss !== undefined) {
            valMetric = Math.sqrt(valLoss);
          }
        } else {
          const allKeys = Object.keys(history.history);
          const metricKeys = allKeys.filter(
            (k) => k !== "loss" && !k.startsWith("val_")
          );
          const metricKey = metricKeys.length > 0 ? metricKeys[0] : "acc";
          metricValue = (history.history[metricKey]?.[0] as number) ?? 0;
          const valMetricKeys = allKeys.filter(
            (k) => k.startsWith("val_") && k !== "val_loss"
          );
          const valMetricKey =
            valMetricKeys.length > 0 ? valMetricKeys[0] : "val_acc";
          valMetric = (history.history[valMetricKey]?.[0] as number) ?? undefined;
        }
        setLoss(lossValue.toFixed(4));
        setLossHistory((prev) => [
          ...prev,
          {
            loss: lossValue,
            metric: metricValue,
            val_loss: valLoss,
            val_metric: valMetric,
          },
        ]);
        setEpochDisplay(epoch);
        const postTrainWeights = (await Promise.all(
          model
            .getWeights()
            .filter((_, i) => i % 2 === 0)
            .map((w) => w.array())
        )) as number[][][];
        const postTrainBiases = (await Promise.all(
          model
            .getWeights()
            .filter((_, i) => i % 2 !== 0)
            .map((b) => b.array())
        )) as number[][];

        if (stopTrainingRef.current) break;
        setWeightSnapshot({ epoch, before: preTrainWeights, after: postTrainWeights, revealedFrom: preTrainWeights.length });
        const sampleIndex = Math.floor(Math.random() * inputs.length);
        const sampleInput = inputs[sampleIndex];
        const { neuronValuesMap } = computeActivations(sampleInput, preTrainWeights, preTrainBiases);
        setPlaybackPhase("forward");
        await playForward({
          model,
          neuronValuesMap,
          parsedWeights: preTrainWeights,
          parsedBiases: preTrainBiases,
        });
        await new Promise((resolve) =>
          setTimeout(resolve, 300 / animationSpeedRef.current)
        );
        if (stopTrainingRef.current) break;
        setPlaybackPhase("backward");
        await playBackward({
          model,
          neuronValuesMap,
          preTrainWeights: preTrainWeights,
          preTrainBiases: preTrainBiases,
          postTrainWeights: postTrainWeights,
          postTrainBiases: postTrainBiases,
        });
        if (valLoss !== undefined && valLoss > prevLoss) {
          wait++;
          if (wait >= patience) {
            console.log("Early stopping triggered.");
            break;
          }
        } else {
          wait = 0;
        }
        prevLoss = valLoss ?? lossValue;
      }
      setPlaybackPhase(stopTrainingRef.current ? "stopped" : "complete");
    } finally {
      xs.dispose();
      ys.dispose();
    }
  };
  const playForward = async (epochLog: {
    model: tf.Sequential;
    neuronValuesMap: Map<string, number>;
    parsedWeights: number[][][];
    parsedBiases: number[][];
  }) => {
    const { neuronValuesMap: valueMap, parsedWeights, parsedBiases } = epochLog;
    const positions = getNeuronPositions();
    const equationMap = new Map<string, string>();
    const layerSizes = [inputNeurons, ...hiddenLayers, outputNeurons];
    const newDisplayedConnections = new Set<string>();
    const newDisplayedWeights = new Map<string, number>();
    let currentWeights: number[][][] = JSON.parse(
      JSON.stringify(parsedWeights as number[][][])
    );
    let currentBiases: number[][] = JSON.parse(
      JSON.stringify(parsedBiases as number[][])
    );
    const layers = parsedWeights.map((layerWeights, layerIdx) => {
      const steps = (layerWeights as number[][]).flatMap(
        (neuronWeights, fromIdx) =>
          neuronWeights.map((weight, toIdx) => ({
            fromIdx,
            toIdx,
            weight,
            bias: parsedBiases[layerIdx]?.[toIdx] ?? 0,
          }))
      );
      return { from: layerIdx, to: layerIdx + 1, steps };
    });
    for (const layer of layers) {
      if (
        layer.to > layerSizes.length - 1 ||
        layer.from >= layerSizes.length - 1
      ) {
        console.error(
          `Invalid layer indices: from=${layer.from}, to=${layer.to}`
        );
        continue;
      }
      const pulses = layer.steps.map((step: any) => {
        const fromIndex = getNeuronIndex(layer.from, step.fromIdx);
        const toIndex = getNeuronIndex(layer.to, step.toIdx);
        const from = positions[fromIndex];
        const to = positions[toIndex];
        const midX = (from.x + to.x) / 2;
        const midY = (from.y + to.y) / 2;
        const controlX = midX - 20;
        const controlY = midY;
        const connectionKey = `${layer.from}-${step.fromIdx}-${step.toIdx}`;
        newDisplayedConnections.add(connectionKey);
        return {
          from,
          to,
          control: { x: controlX, y: controlY },
          progress: 0,
          direction: "forward" as const,
          fromIdx: step.fromIdx,
          toIdx: step.toIdx,
          layerIdx: layer.from,
          weight: step.weight,
          connectionKey,
        };
      });
      let progress = 0;
      while (progress < 1) {
        if (cancelAnimationRef.current) {
          console.log("Forward animation cancelled");
          setPulses([]);
          setDisplayedConnections(new Set());
          setDisplayedWeights(new Map());
          return;
        }
        if (isPausedRef.current) {
          await new Promise<void>((resolve) => {
            pauseResolveRef.current = resolve;
          });
          pauseResolveRef.current = null;
        }
        await new Promise((resolve) =>
          setTimeout(resolve, 16)
        );
        if (cancelAnimationRef.current) return;
        if (isPausedRef.current) continue;
        progress += 0.025 * animationSpeedRef.current;
        const updatedPulses = pulses.map((p) => ({
          ...p,
          progress: Math.min(1, progress),
        }));
        setPulses(updatedPulses);
        setDisplayedConnections(new Set(newDisplayedConnections));
        if (progress >= 1) {
          for (const step of layer.steps) {
            currentWeights[layer.from][step.fromIdx][step.toIdx] = step.weight;
            currentBiases[layer.to - 1][step.toIdx] = step.bias;
            newDisplayedWeights.set(
              `${layer.from}-${step.fromIdx}-${step.toIdx}`,
              step.weight
            );
            const equationKey = `${layer.to}-${step.toIdx}`;
            const weightsToNeuron = currentWeights[layer.from].map(
              (row) => (row[step.toIdx] as number) ?? 0
            );
            const bias = step.bias ?? 0;
            const terms = weightsToNeuron
              .map((w, i) => {
                const inputLabel = layer.from === 0 ? `x${i + 1}` : `h${i + 1}`;
                return `${(w as number).toFixed(2)}·${inputLabel}`;
              })
              .join(" + ");
            const equation = `z = ${terms} + ${bias.toFixed(2)}`;
            equationMap.set(equationKey, equation);
          }
          setWeights([...currentWeights]);
          setBiases([...currentBiases]);
          setDisplayedWeights(new Map(newDisplayedWeights));
          setNeuronEquations(new Map(equationMap));
          setNeuronValues(new Map(valueMap));
        }
      }
      setPulses([]);
      setDisplayedConnections(new Set(newDisplayedConnections));
      await new Promise((resolve) =>
        setTimeout(resolve, 150 / animationSpeedRef.current)
      );
    }
  };
  const playBackward = async (epochLog: {
    model: tf.Sequential;
    neuronValuesMap: Map<string, number>;
    preTrainWeights: number[][][];
    preTrainBiases: number[][];
    postTrainWeights: number[][][];
    postTrainBiases: number[][];
  }) => {
    const {
      neuronValuesMap: valueMap,
      preTrainWeights,
      preTrainBiases,
      postTrainWeights,
      postTrainBiases,
    } = epochLog;
    const positions = getNeuronPositions();
    const equationMap = new Map<string, string>();
    const layerSizes = [inputNeurons, ...hiddenLayers, outputNeurons];
    const newDisplayedConnections = new Set<string>();
    const newDisplayedWeights = new Map<string, number>();
    const currentWeights = preTrainWeights.map((layer, layerIndex) =>
      layer.map((row, from) => row.map((weight, to) => {
        newDisplayedWeights.set(`${layerIndex}-${from}-${to}`, weight);
        return weight;
      }))
    );
    const currentBiases = preTrainBiases.map((layer) => [...layer]);
    const layers = postTrainWeights.map((layerWeights, layerIdx) => {
      const steps = (layerWeights as number[][]).flatMap(
        (neuronWeights, fromIdx) =>
          neuronWeights.map((weight, toIdx) => ({
            fromIdx,
            toIdx,
            weight,
            bias: postTrainBiases[layerIdx]?.[toIdx] ?? 0,
          }))
      );
      return { from: layerIdx, to: layerIdx + 1, steps };
    });
    for (const layer of [...layers].reverse()) {
      if (
        layer.to > layerSizes.length - 1 ||
        layer.from >= layerSizes.length - 1
      ) {
        console.error(
          `Invalid layer indices: from=${layer.from}, to=${layer.to}`
        );
        continue;
      }
      const pulses = layer.steps.map((step: any) => {
        const fromIndex = getNeuronIndex(layer.to, step.toIdx);
        const toIndex = getNeuronIndex(layer.from, step.fromIdx);
        const from = positions[fromIndex];
        const to = positions[toIndex];
        const midX = (from.x + to.x) / 2;
        const midY = (from.y + to.y) / 2;
        const controlX = midX + 20;
        const controlY = midY;
        const connectionKey = `${layer.from}-${step.fromIdx}-${step.toIdx}`;
        newDisplayedConnections.add(connectionKey);
        return {
          from,
          to,
          control: { x: controlX, y: controlY },
          progress: 0,
          direction: "backward" as const,
          fromIdx: step.fromIdx,
          toIdx: step.toIdx,
          layerIdx: layer.from,
          weight: step.weight,
          connectionKey,
        };
      });
      let progress = 0;
      while (progress < 1) {
        if (cancelAnimationRef.current) {
          console.log("Backward animation cancelled");
          setPulses([]);
          setDisplayedConnections(new Set());
          setDisplayedWeights(new Map());
          return;
        }
        if (isPausedRef.current) {
          await new Promise<void>((resolve) => {
            pauseResolveRef.current = resolve;
          });
          pauseResolveRef.current = null;
        }
        await new Promise((resolve) =>
          setTimeout(resolve, 16)
        );
        if (cancelAnimationRef.current) return;
        if (isPausedRef.current) continue;
        progress += 0.025 * animationSpeedRef.current;
        const updatedPulses = pulses.map((p) => ({
          ...p,
          progress: Math.min(1, progress),
        }));

        setPulses(updatedPulses);
        setDisplayedConnections(new Set(newDisplayedConnections));
        if (progress >= 1) {
          for (const step of layer.steps) {
            currentWeights[layer.from][step.fromIdx][step.toIdx] = step.weight;
            currentBiases[layer.to - 1][step.toIdx] = step.bias;
            newDisplayedWeights.set(
              `${layer.from}-${step.fromIdx}-${step.toIdx}`,
              step.weight
            );
            const equationKey = `${layer.to}-${step.toIdx}`;
            const weightsToNeuron = currentWeights[layer.from].map(
              (row) => (row[step.toIdx] as number) ?? 0
            );
            const bias = step.bias ?? 0;
            const terms = weightsToNeuron
              .map((w, i) => {
                const inputLabel = layer.from === 0 ? `x${i + 1}` : `h${i + 1}`;
                return `${(w as number).toFixed(2)}·${inputLabel}`;
              })
              .join(" + ");
            const equation = `z = ${terms} + ${bias.toFixed(2)}`;
            equationMap.set(equationKey, equation);
          }
          setWeightSnapshot((snapshot) => snapshot && { ...snapshot, revealedFrom: layer.from });
          setWeights([...currentWeights]);
          setBiases([...currentBiases]);
          setDisplayedWeights(new Map(newDisplayedWeights));
          setNeuronEquations(new Map(equationMap));
          setNeuronValues(new Map(valueMap));
        }
      }
      setPulses([]);
      setDisplayedConnections(new Set(newDisplayedConnections));
      await new Promise((resolve) =>
        setTimeout(resolve, 150 / animationSpeedRef.current)
      );
    }
  };
  const predict = async (rawInputs: number[]) => {
    if (!model) {
      alert("Please train the model first.");
      return;
    }
    if (rawInputs.length !== inputNeurons) {
      alert(
        `Expected ${inputNeurons} inputs, but received ${rawInputs.length}.`
      );
      return;
    }
    if (rawInputs.some((val) => isNaN(val))) {
      alert("All inputs must be valid numbers.");
      return;
    }
    const normalizedInputs = normalize([rawInputs], inputMin, inputMax)[0];
    setCurrentInputs(normalizedInputs.map((val) => parseFloat(val.toFixed(3))));
    const xs = tf.tensor2d([normalizedInputs]);
    const pred = model.predict(xs) as tf.Tensor;
    let predArray: number[][];
    try {
      predArray = (await pred.array()) as number[][];
    } finally {
      pred.dispose();
      xs.dispose();
    }
    if (problemType === "Regression") {
      predArray = denormalize(predArray, outputMin, outputMax);
    }
    const prediction = predArray[0];
    setOutputs(prediction.map((value) => Number(value.toFixed(3))));
    const modelWeights = model.getWeights();
    const parsedWeights = (await Promise.all(
      modelWeights.filter((_, i) => i % 2 === 0).map((w) => w.array())
    )) as number[][][];
    const parsedBiases = (await Promise.all(
      modelWeights.filter((_, i) => i % 2 !== 0).map((b) => b.array())
    )) as number[][];
    setDebugWeights("Prediction Weights: " + JSON.stringify(parsedWeights));
    setTrainingPhase("Prediction");
    const newDisplayedWeights = new Map<string, number>();
    parsedWeights.forEach((layerWeights, layerIdx) => {
      layerWeights.forEach((neuronWeights, fromIdx) => {
        neuronWeights.forEach((weight, toIdx) => {
          newDisplayedWeights.set(`${layerIdx}-${fromIdx}-${toIdx}`, weight);
        });
      });
    });
    cancelAnimationRef.current = false;
    setDisplayedWeights(newDisplayedWeights);
    const { neuronValuesMap } = computeActivations(normalizedInputs, parsedWeights, parsedBiases);
    await playForward({ model, neuronValuesMap, parsedWeights, parsedBiases });
    setTrainingPhase("");
    return prediction;
  };
  const onDatasetUpload = (data: {
    inputs: number[][];
    outputs: number[][];
    needsOutputNormalization?: boolean;
    featureLabels?: string[];
  }) => {
    if (
      data.inputs.length > 0 &&
      data.outputs.length > 0 &&
      data.inputs.length === data.outputs.length &&
      data.inputs.every((row) => row.length === data.inputs[0].length) &&
      data.outputs.every((row) => row.length === data.outputs[0].length)
    ) {
      setDataset({ inputs: data.inputs, outputs: data.outputs });
      setFeatureLabels(data.featureLabels || []);
      console.log("Dataset uploaded successfully:", { inputs: data.inputs, outputs: data.outputs, featureLabels: data.featureLabels });
      // Reset training state when new dataset is loaded
      setIsTraining(false);
      setIsPaused(false);
      setIsTrained(false);
    }
  };
  useEffect(() => {
    if (dataset.inputs.length > 0) {
      const newInputNeurons = dataset.inputs[0].length;
      const newOutputNeurons = dataset.outputs[0].length;
      setInputNeurons(newInputNeurons);
      setOutputNeurons(newOutputNeurons);
      setWeights(
        initializeZeroWeights(newInputNeurons, hiddenLayers, newOutputNeurons)
      );
      setBiases(initializeZeroBiases(hiddenLayers, newOutputNeurons));
      setLossHistory([]);
      setLoss(null);
      setEpochDisplay(0);
      setWeightSnapshot(null);
      setPlaybackPhase("idle");
      setTrainingError("");
      setNeuronEquations(new Map());
      setNeuronValues(new Map());
      setOutputs([]);
      setCurrentInputs([]);
      setPulses([]);
      setDisplayedConnections(new Set());
      setDisplayedWeights(new Map());
      setModel(null);
      setIsTrained(false);
      setDebugWeights("");
      setTrainingPhase("");
      setInputMin([]);
      setInputMax([]);
      setOutputMin([]);
      setOutputMax([]);
    } else if (
      inputNeurons !== 3 ||
      outputNeurons !== 1 ||
      hiddenLayers.toString() !== "2"
    ) {
      setInputNeurons(3);
      setOutputNeurons(1);
      setHiddenLayers([2]);
      setWeights(initializeZeroWeights(3, [2], 1));
      setBiases(initializeZeroBiases([2], 1));
      setFeatureLabels([]);
    }
  }, [dataset, hiddenLayers, inputNeurons, outputNeurons, problemType, activationFunction]);
  useEffect(() => () => {
    model?.dispose();
  }, [model]);

  const handlePlay = async (epochs: number) => {
    console.log("handlePlay called with epochs:", epochs);
    console.log("Current dataset:", dataset);
    console.log("isPaused:", isPaused);
    console.log("isTraining:", isTraining);
    if (isPaused) {
      setIsPaused(false);
      if (pauseResolveRef.current) {
        pauseResolveRef.current();
        pauseResolveRef.current = null;
      }
    } else {
      setTrainingError("");
      setRunNumber((previous) => previous + 1);
      try {
        await trainModel(epochs);
      } catch (error) {
        setTrainingError(error instanceof Error ? error.message : String(error));
        setIsTrained(false);
        setPlaybackPhase("idle");
      } finally {
        setIsTraining(false);
        setIsPaused(false);
      }
    }
  };
  const handlePause = () => {
    if (isTraining && !isPaused) {
      setIsPaused(true);
    }
  };
  const handleStop = () => {
    stopTrainingRef.current = true;
    cancelAnimationRef.current = true;
    setIsPaused(false);
    if (pauseResolveRef.current) {
      pauseResolveRef.current();
      pauseResolveRef.current = null;
    }
    setPulses([]);
    setDisplayedConnections(new Set());
    setDisplayedWeights(new Map());
    setCurrentInputs([]);
    setDebugWeights("");
    setTrainingPhase("");
    console.log("Stop training triggered, clearing visualizations");
  };

  const handlePredict = async (inputs: number[]) => {
    setIsPredicting(true);
    setTrainingError("");
    try {
      return await predict(inputs);
    } catch (error) {
      setTrainingError(error instanceof Error ? error.message : String(error));
    } finally {
      setIsPredicting(false);
    }
  };

  const exportMetrics = () => {
    const metric = problemType === "Regression" ? "normalized_rmse" : "accuracy";
    const rows = lossHistory.map((entry, index) =>
      [index + 1, entry.loss, entry.metric, entry.val_loss, entry.val_metric].join(",")
    );
    const csv = [`epoch,training_loss,training_${metric},validation_loss,validation_${metric}`, ...rows].join("\r\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "neuroviz-training.csv";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const busy = isTraining || isPredicting || isDatasetLoading;
  const [phaseTitle, phaseDescription] = playbackMessages[playbackPhase];
  const status = isPredicting ? "Predicting" : isTraining ? (isPaused ? "Paused" : "Training") : lossHistory.length > 0 ? "Run ended" : "Ready";
  const architecture = [inputNeurons, ...hiddenLayers, outputNeurons];
  const parameters = architecture.slice(1).reduce(
    (count, units, index) => count + (architecture[index] + 1) * units,
    0
  );

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="#workspace"><span className="brand-icon" aria-hidden="true"><i /><i /><i /><i /></span>NeuroViz</a>
          <nav className="topbar-links" aria-label="Workspace">
            <a className="guide-link" href="#weight-title">Weight changes</a>
            <a className="guide-link" href="#reading-the-graph" onClick={() => {
              const guide = document.querySelector<HTMLDetailsElement>("#reading-the-graph");
              if (guide) guide.open = true;
            }}>Graph guide</a>
          </nav>
        </div>
      </header>
      <main id="workspace" className="workspace">
        <header className="workspace-heading">
          <h1>See how a neural network learns</h1>
          <p>Follow a sample through the forward pass, then see when each layer’s updated weights are revealed.</p>
        </header>
        <div className="lab-layout">
          <aside className="settings" aria-label="Experiment settings">
            <section className="card run-card" aria-label="Training controls">
              <div className="card-heading"><h2>Training run</h2><span className="status" role="status">{status}</span></div>
              <div className="run-progress"><span>Epoch {epochDisplay} / {epochs}</span><span>{loss ? `Loss ${loss}` : "Awaiting training"}</span></div>
              <progress aria-label="Completed epochs" value={epochDisplay} max={epochs} />
              <div className="run-actions">
                <button className="primary" type="button" onClick={() => isTraining && !isPaused ? handlePause() : void handlePlay(epochs)} disabled={isPredicting || isDatasetLoading}>
                  {isTraining ? (isPaused ? "Resume" : "Pause") : "Start training"}
                </button>
                <button type="button" onClick={handleStop} disabled={!isTraining}>Stop</button>
              </div>
              {trainingError && <p className="error" role="alert">{trainingError}</p>}
            </section>
            <details className="card settings-group" open>
              <summary>Dataset <span>{dataset.inputs.length} rows</span></summary>
              <fieldset disabled={busy}>
                <DatasetSelector
                  onDatasetLoad={onDatasetUpload}
                  onLoadingChange={setIsDatasetLoading}
                  onInputNeuronsChange={setInputNeurons}
                  onOutputNeuronsChange={setOutputNeurons}
                  onProblemTypeChange={setProblemType}
                  problemType={problemType}
                />
              </fieldset>
            </details>
            <details className="card settings-group" open>
              <summary>Network settings</summary>
              <div className="settings-body">
                <NetworkControls
                hiddenLayers={hiddenLayers}
                setHiddenLayers={setHiddenLayers}
                inputNeurons={inputNeurons}
                setInputNeurons={setInputNeurons}
                outputNeurons={outputNeurons}
                setOutputNeurons={setOutputNeurons}
                activationFunction={activationFunction}
                setActivationFunction={setActivationFunction}
                problemType={problemType}
                setProblemType={setProblemType}
                showWeights={showWeights}
                setShowWeights={setShowWeights}
                onPredict={handlePredict}
                isBusy={busy}
                canPredict={isTrained && lossHistory.length > 0}
                lineThicknessMode={lineThicknessMode}
                setLineThicknessMode={setLineThicknessMode}
                zoomLevel={zoomLevel}
                setZoomLevel={setZoomLevel}
                animationSpeed={animationSpeed}
                setAnimationSpeed={setAnimationSpeed}
                learningRate={learningRate}
                setLearningRate={setLearningRate}
                hasDataset={dataset.inputs.length > 0}
                epochs={epochs}
                setEpochs={setEpochs}
              />
                {outputs.length > 0 && <p aria-live="polite">Prediction values · {outputs.join(", ")}</p>}
              </div>
            </details>
          </aside>
          <div className="visualizations">
            <section className="card network-card" aria-labelledby="network-title">
              <div className="card-heading network-heading">
                <div><h2 id="network-title">Network architecture</h2><p>{problemType} · {architecture.join(" → ")}</p></div>
                <div className="parameter-count"><strong>{parameters.toLocaleString()}</strong><span>Parameters</span></div>
              </div>
              <div className="playback-caption" data-phase={playbackPhase} role="status">
                <strong>{isPredicting ? "Prediction" : isPaused ? `Paused · ${phaseTitle}` : phaseTitle}</strong>
                <p>{isPredicting ? "Green pulses show how your test inputs travel through the trained model." : phaseDescription}</p>
              </div>
              <div className="graph-panel">
                <NetworkGraph
                key={`${inputNeurons}-${outputNeurons}`}
                inputNeurons={inputNeurons}
                hiddenLayers={hiddenLayers}
                outputNeurons={outputNeurons}
                weights={weights}
                biases={biases}
                activationFunction={activationFunction}
                pulses={pulses}
                neuronEquations={neuronEquations}
                neuronValues={neuronValues}
                showWeights={showWeights}
                lineThicknessMode={lineThicknessMode}
                zoomLevel={zoomLevel}
                epochDisplay={epochDisplay}
                problemType={problemType}
                currentInputs={currentInputs}
                outputs={outputs}
                hasDataset={
                  dataset.inputs.length > 0 && dataset.outputs.length > 0
                }
                isTrained={isTrained}
                displayedWeights={displayedWeights}
                displayedConnections={displayedConnections}
                featureLabels={featureLabels}
              />
              </div>
              <div className="graph-legend">
                <span><i className="legend-input" />Input</span>
                <span><i className="legend-hidden" />Hidden</span>
                <span><i className="legend-output" />Output</span>
                <span><i className="legend-forward" />Forward pulse</span>
                <span><i className="legend-backward" />Backward pulse</span>
              </div>
              <details className="graph-help" id="reading-the-graph">
                <summary>How to read the graph</summary>
                <ol>
                  <li><strong>Start with Iris.</strong> Each input is a flower measurement. The three outputs represent the three Iris species.</li>
                  <li><strong>Watch the forward pass.</strong> Green pulses follow a sample through the layers. Hover over a neuron to inspect its weighted sum.</li>
                  <li><strong>Watch weights update.</strong> Red pulses travel backward as the visualization reveals the weight changes made during the epoch. Pause and use Weight changes to compare the two values.</li>
                  <li><strong>Compare runs.</strong> Export the metrics, change the learning rate or hidden layers, and train again.</li>
                </ol>
              </details>
            </section>
            <section className="card metrics-card weight-card" aria-labelledby="weight-title">
              <div className="card-heading">
                <div><h2 id="weight-title">Weight changes</h2><p>See the same connections before and after training on an epoch. Change is the after value minus the before value.</p></div>
              </div>
              <WeightChanges key={`${runNumber}-${architecture.join("-")}`} snapshot={weightSnapshot} />
            </section>
            <section className="card metrics-card" aria-labelledby="metrics-title">
              <div className="card-heading">
                <div><h2 id="metrics-title">Training metrics</h2><p>{problemType === "Regression" ? "Loss and RMSE on normalized targets" : "Loss and accuracy by epoch"}</p></div>
                <button type="button" onClick={exportMetrics} disabled={lossHistory.length === 0}>Export CSV</button>
              </div>
              {lossHistory.length > 0 ? (
                <div className="chart"><LossChart lossHistory={lossHistory} problemType={problemType} /></div>
              ) : <p className="empty-metrics">Start training to see the first epoch here.</p>}
            </section>
            {debugWeights && (
              <details className="card settings-group">
                <summary>Prediction weights</summary>
                <div className="settings-body weight-table"><DebugWeightsDisplay debugWeights={debugWeights} trainingPhase={trainingPhase} /></div>
              </details>
            )}
          </div>
        </div>
      </main>
    </>
  );
});
export default NeuralNetworkVisualizer;
