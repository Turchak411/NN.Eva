using System;
using System.Collections.Generic;
using System.IO;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Format of dataset files: separators, CSV, header, comments, error messages
    /// </summary>
    public class UnitTestDatasetFormat
    {
        private string _testFolder;

        [SetUp]
        public void Setup()
        {
            _testFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "DatasetFormatTest");

            if (Directory.Exists(_testFolder))
            {
                Directory.Delete(_testFolder, true);
            }

            Directory.CreateDirectory(_testFolder);
        }

        private string WriteFile(string name, params string[] lines)
        {
            string path = Path.Combine(_testFolder, name);
            File.WriteAllLines(path, lines);
            return path;
        }

        private static TrainingConfiguration CreateTrainingConfiguration(string inputPath, string outputPath)
        {
            return new TrainingConfiguration
            {
                TrainingAlgorithmType = TrainingAlgorithmType.RProp,
                StartIteration = 0,
                EndIteration = 3,
                InputDatasetFilename = inputPath,
                OutputDatasetFilename = outputPath
            };
        }

        [Test]
        public void DefaultFormat_SpacesTabsEmptyLinesAndComments()
        {
            string path = WriteFile("dataset.txt",
                "# comment before the data",
                "  0.5   1\t2  ",
                "",
                "\t",
                "# comment between the rows",
                "3\t\t4 5");

            List<double[]> dataset = FileManager.LoadTrainingDataset(path);

            ClassicAssert.AreEqual(2, dataset.Count);
            CollectionAssert.AreEqual(new[] { 0.5, 1.0, 2.0 }, dataset[0]);
            CollectionAssert.AreEqual(new[] { 3.0, 4.0, 5.0 }, dataset[1]);
        }

        [Test]
        public void DefaultFormat_NotANumber_ErrorHasLineAndColumn()
        {
            string path = WriteFile("dataset.txt",
                "# comment",
                "1 2 3",
                "4 x 6");

            var exception = Assert.Throws<FormatException>(() => FileManager.LoadTrainingDataset(path));

            StringAssert.Contains("line 3, column 2", exception.Message);
            StringAssert.Contains("\"x\"", exception.Message);
        }

        [Test]
        public void Csv_CommaSeparatorAndHeader_Loaded()
        {
            string inputPath = WriteFile("input.csv",
                "x1,x2",
                "0.5, 1",
                "2 ,-1.5e-3");
            string outputPath = WriteFile("output.csv",
                "y",
                "1",
                "0");

            TrainingConfiguration trainingConfig = CreateTrainingConfiguration(inputPath, outputPath);
            trainingConfig.DatasetColumnSeparator = ',';
            trainingConfig.DatasetHasHeader = true;

            ClassicAssert.IsTrue(FileManager.TryLoadTrainingDatasets(trainingConfig, out var inputSets, out var outputSets));

            ClassicAssert.AreEqual(2, inputSets.Count);
            CollectionAssert.AreEqual(new[] { 0.5, 1.0 }, inputSets[0]);
            CollectionAssert.AreEqual(new[] { 2.0, -1.5e-3 }, inputSets[1]);
            CollectionAssert.AreEqual(new[] { 1.0 }, outputSets[0]);
            CollectionAssert.AreEqual(new[] { 0.0 }, outputSets[1]);
        }

        [Test]
        public void Csv_SemicolonSeparatorAndDecimalComma_Loaded()
        {
            string path = WriteFile("dataset.csv",
                "0,5;1,25;3",
                "-2;0.75;1e2");

            TrainingConfiguration trainingConfig = CreateTrainingConfiguration(path, path);
            trainingConfig.DatasetColumnSeparator = ';';

            List<double[]> dataset = FileManager.LoadTrainingDataset(path, trainingConfig);

            CollectionAssert.AreEqual(new[] { 0.5, 1.25, 3.0 }, dataset[0]);
            CollectionAssert.AreEqual(new[] { -2.0, 0.75, 100.0 }, dataset[1]);
        }

        [Test]
        public void Csv_MissingValue_ErrorHasLineAndColumn()
        {
            string path = WriteFile("dataset.csv",
                "a,b,c",
                "1,2,3",
                "4,,6");

            TrainingConfiguration trainingConfig = CreateTrainingConfiguration(path, path);
            trainingConfig.DatasetColumnSeparator = ',';
            trainingConfig.DatasetHasHeader = true;

            var exception = Assert.Throws<FormatException>(() => FileManager.LoadTrainingDataset(path, trainingConfig));

            StringAssert.Contains("line 3, column 2", exception.Message);
            StringAssert.Contains("missing", exception.Message);
        }

        [Test]
        public void HeaderInDefaultFormat_Skipped()
        {
            string path = WriteFile("dataset.txt",
                "# header follows",
                "x1 x2",
                "1 2");

            TrainingConfiguration trainingConfig = CreateTrainingConfiguration(path, path);
            trainingConfig.DatasetHasHeader = true;

            List<double[]> dataset = FileManager.LoadTrainingDataset(path, trainingConfig);

            ClassicAssert.AreEqual(1, dataset.Count);
            CollectionAssert.AreEqual(new[] { 1.0, 2.0 }, dataset[0]);
        }

        [TestCase('.')]
        [TestCase('-')]
        [TestCase('+')]
        [TestCase('e')]
        [TestCase('5')]
        [TestCase('#')]
        public void ColumnSeparator_PartOfNumber_Throws(char separator)
        {
            var trainingConfig = new TrainingConfiguration();

            Assert.Throws<ArgumentException>(() => trainingConfig.DatasetColumnSeparator = separator);
        }

        [TestCase(',')]
        [TestCase(';')]
        [TestCase('\t')]
        [TestCase('|')]
        public void ColumnSeparator_Allowed(char separator)
        {
            var trainingConfig = new TrainingConfiguration { DatasetColumnSeparator = separator };

            ClassicAssert.AreEqual(separator, trainingConfig.DatasetColumnSeparator);
        }

        [Test]
        public void LoadTestDataset_TabsAndEmptyLines()
        {
            string path = WriteFile("test.txt",
                "first\t0\t1",
                "",
                "second  1 0 ");

            List<TrainObject> testSet = FileManager.LoadTestDataset(path);

            ClassicAssert.AreEqual(2, testSet.Count);
            ClassicAssert.AreEqual("first", testSet[0]._content);
            CollectionAssert.AreEqual(new[] { 0.0, 1.0 }, testSet[0]._vectorValues);
            ClassicAssert.AreEqual("second", testSet[1]._content);
            CollectionAssert.AreEqual(new[] { 1.0, 0.0 }, testSet[1]._vectorValues);
        }

        [Test]
        public void Train_CsvDatasets_NetworkIsTrained()
        {
            string memoryFolder = Path.Combine(_testFolder, "Memory");
            var structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

            string inputPath = WriteFile("input.csv", "x1;x2", "0;0", "0;1", "1;0", "1;1");
            string outputPath = WriteFile("output.csv", "y", "0", "0", "0", "1");

            TrainingConfiguration trainingConfig = CreateTrainingConfiguration(inputPath, outputPath);
            trainingConfig.DatasetColumnSeparator = ';';
            trainingConfig.DatasetHasHeader = true;

            var serviceEvaNN = new ServiceEvaNN();
            ClassicAssert.IsTrue(serviceEvaNN.CreateNetwork(memoryFolder, structure));

            string memoryPath = Path.Combine(memoryFolder, "memory.txt");
            var oldWriteTime = new DateTime(2000, 1, 1, 0, 0, 0, DateTimeKind.Utc);
            File.SetLastWriteTimeUtc(memoryPath, oldWriteTime);

            serviceEvaNN.Train(trainingConfig, false);

            ClassicAssert.Greater(File.GetLastWriteTimeUtc(memoryPath), oldWriteTime, "Datasets are loaded and the trained memory is saved");
        }
    }
}
