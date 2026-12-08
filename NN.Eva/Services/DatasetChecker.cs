using NN.Eva.Models;
using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.IO.Compression;
using System.Linq;

namespace NN.Eva.Services
{
    /// <summary>
    /// Checks of datasets used by ServiceEvaNN.Train. Will be internal in 2.0
    /// </summary>
    [Obsolete("DatasetChecker will be internal in 2.0: ServiceEvaNN.Train checks the datasets itself, " +
              "the similarity report is made by ServiceEvaNN.CheckDatasetsVectorsSimilarity. See docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
    public class DatasetChecker
    {
        public bool CheckInputDataset(ref string errorMessage, TrainingConfiguration trainConfig, NetworkStructure networkStructure)
        {
            return CheckInputDataset(ref errorMessage, FileManager.LoadTrainingDataset(trainConfig.InputDatasetFilename, trainConfig), networkStructure);
        }

        /// <summary>
        /// Checking already loaded input dataset (all rows)
        /// </summary>
        internal bool CheckInputDataset(ref string errorMessage, List<double[]> dataset, NetworkStructure networkStructure)
        {
            if (dataset.Count == 0)
            {
                errorMessage += "Input dataset is empty!\n";
                return false;
            }

            for(int i = 0; i < dataset.Count; i++)
            {
                if (dataset[i].Length != networkStructure.InputVectorLength)
                {
                    errorMessage += $"-----------------------------------------\n" +
                                    $"Input dataset's rows does not match existent network's structure!\n" +
                                    $"Network structure requires: { networkStructure.InputVectorLength } rows.\n" +
                                    $"Input dataset has: { dataset[i].Length } rows.\n" +
                                    $"-----------------------------------------\n";
                    return false;
                }
            }

            errorMessage += "";
            return true;
        }

        public bool CheckOutputDataset(ref string errorMessage, TrainingConfiguration trainConfig, NetworkStructure networkStructure)
        {
            return CheckOutputDataset(ref errorMessage, FileManager.LoadTrainingDataset(trainConfig.OutputDatasetFilename, trainConfig), networkStructure);
        }

        /// <summary>
        /// Checking already loaded output dataset (all rows)
        /// </summary>
        internal bool CheckOutputDataset(ref string errorMessage, List<double[]> dataset, NetworkStructure networkStructure)
        {
            if (dataset.Count == 0)
            {
                errorMessage += "Output dataset is empty!\n";
                return false;
            }

            for (int i = 0; i < dataset.Count; i++)
            {
                if (dataset[i].Length != networkStructure.NeuronsByLayers[networkStructure.NeuronsByLayers.Length - 1])
                {
                    errorMessage += $"-----------------------------------------\n" +
                                    $"Output dataset's rows does not match existent network's structure!\n" +
                                    $"Network structure requires: { networkStructure.NeuronsByLayers[networkStructure.NeuronsByLayers.Length - 1] } rows.\n" +
                                    $"Output dataset has: { dataset[i].Length } rows.\n" +
                                    $"-----------------------------------------\n";
                    return false;
                }
            }

            errorMessage += "no_errors";
            return true;
        }

        public bool CheckTrainingSetsCounts(ref string errorMessage, TrainingConfiguration trainConfig)
        {
            return CheckTrainingSetsCounts(ref errorMessage,
                                           FileManager.LoadTrainingDataset(trainConfig.InputDatasetFilename, trainConfig),
                                           FileManager.LoadTrainingDataset(trainConfig.OutputDatasetFilename, trainConfig));
        }

        /// <summary>
        /// Checking rows counts of already loaded datasets
        /// </summary>
        internal bool CheckTrainingSetsCounts(ref string errorMessage, List<double[]> inputSets, List<double[]> outputSets)
        {
            if (inputSets.Count != outputSets.Count)
            {
                errorMessage += $"-----------------------------------------\n" +
                                $"Training dataset's rows count does not equals!\n" +
                                $"Input dataset has: { inputSets.Count } rows.\n" +
                                $"Output dataset has: { outputSets.Count } rows.\n" +
                                $"-----------------------------------------\n";
                return false;
            }

            errorMessage += "no_errors";
            return true;
        }

        public void DoSimilarityGraphicReport(TrainingConfiguration trainConfig, string reportFilename)
        {
            // Only input vectors are compared, so the whole input file is loaded in its own order:
            DoSimilarityGraphicReport(FileManager.LoadTrainingDataset(trainConfig.InputDatasetFilename, trainConfig), reportFilename);
        }

        public void DoSimilarityGraphicReport(string inputSetFilepath, string reportFilename)
        {
            DoSimilarityGraphicReport(FileManager.LoadTrainingDataset(inputSetFilepath), reportFilename);
        }

        private void DoSimilarityGraphicReport(List<double[]> inputSets, string reportFilename)
        {
            List<double> avgDistances = new List<double>();

            for (int i = 0; i < inputSets.Count; i++)
            {
                double avgDistance = 5.0;

                for (int k = 0; k < inputSets.Count; k++)
                {
                    if (i != k)
                    {
                        avgDistance += GetSimilarity(inputSets[i], inputSets[k]);
                    }
                }

                avgDistances.Add(avgDistance / (inputSets.Count - 1));
            }

            // Define bottom line (value) for graphic:
            double botValue = avgDistances.Max();

            // Creating the report file:
            CreateReportFile(reportFilename, inputSets, avgDistances, botValue, 75);
        }

        private double GetSimilarity(double[] set0, double[] set1)
        {
            double upValue = 0;
            double downValueLeft = 0;
            double downValueRight = 0;

            for (int i = 0; i < set0.Length; i++)
            {
                upValue += set0[i] * set1[i];
                downValueLeft += set0[i] * set0[i] + 1e-16;
                downValueRight += set1[i] * set1[i] + 1e-16;
            }

            return upValue / (Math.Sqrt(downValueLeft) * Math.Sqrt(downValueRight));
        }

        private void CreateReportFile(string reportFilename, List<double[]> inputSets, List<double> avgDistances, double botValue, int imgHeight)
        {
            if(Directory.Exists(reportFilename))
            {
                Directory.Delete(reportFilename);
            }

            Directory.CreateDirectory(reportFilename);

            // Drawing result image:
            CreateVisualisationFiles(Path.Combine(reportFilename, reportFilename), inputSets, avgDistances, botValue, 75);

            // Zipping all files:
            ZipFile.CreateFromDirectory(reportFilename, reportFilename + ".zip");
            Directory.Delete(reportFilename, true);
        }

        private void CreateVisualisationFiles(string generalFilePath, List<double[]> inputSets, List<double> avgDistances, double botValue, int imgHeight = 75)
        {
            // Create empty image:
            Bitmap bitmapImg = new Bitmap(avgDistances.Count, imgHeight);

            // For metafile:
            List<Tuple<double[], int>> dangerCloseStatusSets = new List<Tuple<double[], int>>();

            // Setting pixels:
            for (int x = 0; x < bitmapImg.Width; x++)
            {
                double percent = avgDistances[x] / botValue;

                if (percent < 0.5)
                {
                    dangerCloseStatusSets.Add(Tuple.Create(inputSets[x], x));
                }

                Color columnColor = Color.FromArgb((int)(255 * (1 - percent)), (int)(255 * percent), 0);

                for (int y = 0; y < bitmapImg.Height; y++)
                {
                    bitmapImg.SetPixel(x, y, columnColor);
                }
            }

            // Saving img:
            using (MemoryStream memory = new MemoryStream())
            {
                using (FileStream fs = new FileStream(generalFilePath + ".png", FileMode.Create, FileAccess.ReadWrite))
                {
                    bitmapImg.Save(memory, ImageFormat.Png);
                    byte[] bytes = memory.ToArray();
                    fs.Write(bytes, 0, bytes.Length);
                }
            }

            CreateMetafile(generalFilePath, dangerCloseStatusSets);
        }

        private void CreateMetafile(string generalFilePath, List<Tuple<double[], int>> dangerCloseStatusSets)
        {
            string filePath = generalFilePath + ".txt";

            WriteStatusSetToMeta(filePath, "=============\nDangerously sets:\n=============\n", dangerCloseStatusSets);
        }

        private void WriteStatusSetToMeta(string filePath, string segmentMsg, List<Tuple<double[], int>> statusSets)
        {
            using (StreamWriter fileWriter = new StreamWriter(filePath, true))
            {
                fileWriter.WriteLine(segmentMsg);

                foreach(Tuple<double[], int> row in statusSets)
                {
                    fileWriter.Write($"[Row number: {row.Item2}]\t");

                    foreach (double rowValue in row.Item1)
                    {
                        fileWriter.Write(" " + rowValue);
                    }

                    fileWriter.WriteLine();
                }
            }
        }
    }
}
