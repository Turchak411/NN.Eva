using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Messages of the dataset checks (3.7), the similarity report (3.8), elapsed time and training logs (3.9)
    /// </summary>
#pragma warning disable CS0618 // DatasetChecker will be internal in 2.0
    public class UnitTestReports
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

        private string _workFolder;

        [SetUp]
        public void Setup()
        {
            _workFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "ReportsTest");

            if (Directory.Exists(_workFolder))
            {
                Directory.Delete(_workFolder, true);
            }

            Directory.CreateDirectory(_workFolder);
        }

        #region 3.7: dataset checks

        [Test]
        public void CheckInputDataset_WrongVectorLength_NamesRowAndValues()
        {
            string errorMessage = "";
            var dataset = new List<double[]> { new double[] { 0, 1 }, new double[] { 0, 1, 1 } };

            ClassicAssert.IsFalse(new DatasetChecker().CheckInputDataset(ref errorMessage, dataset, Structure));

            StringAssert.Contains("Data row 2", errorMessage);
            StringAssert.Contains("has 3 values (columns), but the network's input vector length is 2", errorMessage);
            StringAssert.DoesNotContain("rows.", errorMessage, "Before, the vector length was called \"rows\"");
        }

        [Test]
        public void CheckOutputDataset_WrongVectorLength_NamesRowAndValues()
        {
            string errorMessage = "";
            var dataset = new List<double[]> { new double[] { 0, 1 } };

            ClassicAssert.IsFalse(new DatasetChecker().CheckOutputDataset(ref errorMessage, dataset, Structure));

            StringAssert.Contains("Data row 1", errorMessage);
            StringAssert.Contains("has 2 values (columns), but the number of neurons in the network's output layer is 1", errorMessage);
        }

        [Test]
        public void CheckTrainingSetsCounts_DifferentCounts_ReportedWithoutException()
        {
            string errorMessage = "";
            var inputSets = new List<double[]> { new double[] { 0, 1 }, new double[] { 1, 1 } };
            var outputSets = new List<double[]> { new double[] { 0 } };

            ClassicAssert.IsFalse(new DatasetChecker().CheckTrainingSetsCounts(ref errorMessage, inputSets, outputSets));

            StringAssert.Contains("Input dataset has: 2 rows", errorMessage);
            StringAssert.Contains("Output dataset has: 1 rows", errorMessage);
        }

        #endregion

        #region 3.8: similarity report

        [Test]
        public void NormalizeSimilarities_NegativeValues_InZeroToOne()
        {
            // Before, the similarity was divided by the highest one (here negative): the value was out of [0, 1]
            List<double> normalized = DatasetChecker.NormalizeSimilarities(new List<double> { -0.5, -0.2, -0.1 });

            ClassicAssert.AreEqual(0.0, normalized[0], 1e-12);
            ClassicAssert.AreEqual(0.75, normalized[1], 1e-12);
            ClassicAssert.AreEqual(1.0, normalized[2], 1e-12);
        }

        [Test]
        public void NormalizeSimilarities_AllEqual_NoOutliers()
        {
            CollectionAssert.AreEqual(new[] { 1.0, 1.0, 1.0 }, DatasetChecker.NormalizeSimilarities(new List<double> { 0.0, 0.0, 0.0 }));
        }

        private string WriteDataset(string name, string text)
        {
            string path = Path.Combine(_workFolder, name);
            File.WriteAllText(path, text);
            return path;
        }

        /// <summary>
        /// Making the report in the work folder (the report is written to the current directory) and reading its text part
        /// </summary>
        private string MakeReport(string datasetPath)
        {
            string currentDirectory = Directory.GetCurrentDirectory();
            Directory.SetCurrentDirectory(_workFolder);

            try
            {
                new DatasetChecker().DoSimilarityGraphicReport(datasetPath, "report");

                using (ZipArchive archive = ZipFile.OpenRead(Path.Combine(_workFolder, "report.zip")))
                {
                    ClassicAssert.IsNotNull(archive.GetEntry("report.png"));

                    using (StreamReader reader = new StreamReader(archive.GetEntry("report.txt")!.Open()))
                    {
                        return reader.ReadToEnd();
                    }
                }
            }
            finally
            {
                Directory.SetCurrentDirectory(currentDirectory);
            }
        }

        [Test]
        public void SimilarityReport_Image_ColumnPerRow()
        {
            // Rows 1 and 2 are the least similar (red), row 3 - the most similar (green)
            MakeReport(WriteDataset("image.txt", "1 0\n-1 0\n0 1\n"));

            using (ZipArchive archive = ZipFile.OpenRead(Path.Combine(_workFolder, "report.zip")))
            using (Stream png = archive.GetEntry("report.png")!.Open())
            using (var buffer = new MemoryStream())
            {
                png.CopyTo(buffer);

                int[,] image = DecodePng(buffer.ToArray());

                ClassicAssert.AreEqual(3, image.GetLength(0));
                ClassicAssert.AreEqual(75, image.GetLength(1));

                int[] expected = { 0xFF0000, 0xFF0000, 0x00FF00 };

                // Every column has one color:
                for (int x = 0; x < image.GetLength(0); x++)
                {
                    for (int y = 0; y < image.GetLength(1); y++)
                    {
                        ClassicAssert.AreEqual(expected[x], image[x, y], $"Pixel ({x}, {y})");
                    }
                }
            }
        }

        [Test]
        public void TrainingLog_SystemCharacteristics_WithoutWindowsApi()
        {
            // Before, WMI (Windows only) was used, and the processor name and clock speed were always "-":
            using (var writer = new StringWriter())
            {
                Logger.WriteSystemCharacteristics(writer);

                string text = writer.ToString();

                StringAssert.Contains("OS: " + System.Runtime.InteropServices.RuntimeInformation.OSDescription.Trim(), text);
                StringAssert.Contains("Runtime: ", text);
                StringAssert.Contains("Processors count: " + Environment.ProcessorCount, text);
                StringAssert.DoesNotContain(": -", text);
            }
        }

        [Test]
        public void PngWriter_Checksums_KnownValues()
        {
            // Check values of CRC-32 (ISO 3309, as in PNG and zip) and Adler-32 (RFC 1950):
            ClassicAssert.AreEqual(0xCBF43926u, PngWriter.UpdateCrc(0xFFFFFFFF, System.Text.Encoding.ASCII.GetBytes("123456789")) ^ 0xFFFFFFFF);
            ClassicAssert.AreEqual(0x11E60398u, PngWriter.Adler32(System.Text.Encoding.ASCII.GetBytes("Wikipedia")));
        }

        [Test]
        public void PngWriter_Image_DecodedBack()
        {
            using (var stream = new MemoryStream())
            {
                PngWriter.Write(stream, 4, 3, (x, y) => (x * 60) << 16 | (y * 100) << 8 | (x + y));

                int[,] image = DecodePng(stream.ToArray());

                for (int x = 0; x < 4; x++)
                {
                    for (int y = 0; y < 3; y++)
                    {
                        ClassicAssert.AreEqual((x * 60) << 16 | (y * 100) << 8 | (x + y), image[x, y], $"Pixel ({x}, {y})");
                    }
                }
            }
        }

        /// <summary>
        /// Minimal PNG decoder for the images of PngWriter (8-bit RGB, no interlacing, filter "None"):
        /// checks the signature, the CRC of every chunk and the zlib stream; colors as 0xRRGGBB [x, y].
        /// System.Drawing is not used: it works on Windows only
        /// </summary>
        private static int[,] DecodePng(byte[] png)
        {
            byte[] signature = { 137, 80, 78, 71, 13, 10, 26, 10 };
            CollectionAssert.AreEqual(signature, png.Take(8).ToArray(), "PNG signature");

            int width = 0;
            int height = 0;
            var idat = new MemoryStream();
            bool hasEnd = false;

            for (int offset = 8; offset < png.Length;)
            {
                int length = ReadBigEndian(png, offset);
                string type = System.Text.Encoding.ASCII.GetString(png, offset + 4, 4);
                byte[] typeAndData = png.Skip(offset + 4).Take(4 + length).ToArray();

                uint crc = PngWriter.UpdateCrc(0xFFFFFFFF, typeAndData) ^ 0xFFFFFFFF;
                ClassicAssert.AreEqual(crc, (uint)ReadBigEndian(png, offset + 8 + length), $"CRC of {type}");

                switch (type)
                {
                    case "IHDR":
                        width = ReadBigEndian(png, offset + 8);
                        height = ReadBigEndian(png, offset + 12);
                        CollectionAssert.AreEqual(new byte[] { 8, 2, 0, 0, 0 }, png.Skip(offset + 16).Take(5).ToArray(),
                                                  "8 bits, RGB, deflate, adaptive filtering, no interlacing");
                        break;
                    case "IDAT":
                        idat.Write(png, offset + 8, length);
                        break;
                    case "IEND":
                        ClassicAssert.AreEqual(0xAE426082u, crc, "The CRC of IEND is a constant");
                        hasEnd = true;
                        break;
                }

                offset += 12 + length;
            }

            ClassicAssert.IsTrue(hasEnd, "IEND");

            byte[] scanlines;

            using (var zlib = new ZLibStream(new MemoryStream(idat.ToArray()), CompressionMode.Decompress))
            using (var result = new MemoryStream())
            {
                zlib.CopyTo(result);
                scanlines = result.ToArray();
            }

            ClassicAssert.AreEqual(height * (1 + 3 * width), scanlines.Length);

            int[,] image = new int[width, height];

            for (int y = 0; y < height; y++)
            {
                int rowStart = y * (1 + 3 * width);
                ClassicAssert.AreEqual(0, scanlines[rowStart], "Filter \"None\"");

                for (int x = 0; x < width; x++)
                {
                    int i = rowStart + 1 + 3 * x;
                    image[x, y] = scanlines[i] << 16 | scanlines[i + 1] << 8 | scanlines[i + 2];
                }
            }

            return image;
        }

        private static int ReadBigEndian(byte[] buffer, int offset)
        {
            return buffer[offset] << 24 | buffer[offset + 1] << 16 | buffer[offset + 2] << 8 | buffer[offset + 3];
        }

        [Test]
        public void SimilarityReport_OppositeVectors_ReportCreated()
        {
            // Average similarities are negative or zero: before, Color.FromArgb threw an exception
            string datasetPath = WriteDataset("opposite.txt", "1 0\n-1 0\n0 1\n");

            string report = MakeReport(datasetPath);

            StringAssert.Contains("cosine similarity", report);
            StringAssert.Contains("Least similar rows (possible outliers or mistakes in the data): 2", report);
            StringAssert.Contains("[Data row 1]", report);
            StringAssert.Contains("[Data row 2]", report);
            StringAssert.DoesNotContain("[Data row 3]", report);
            StringAssert.Contains("Average similarity: -0.5", report, "Culture-invariant numbers, the sum starts from 0");
            StringAssert.Contains("Values: -1 0", report);
        }

        [Test]
        public void SimilarityReport_OneRow_Throws()
        {
            // Before - a division by zero
            string datasetPath = WriteDataset("one_row.txt", "1 0\n");

            Assert.Throws<InvalidDataException>(() => new DatasetChecker().DoSimilarityGraphicReport(datasetPath, Path.Combine(_workFolder, "one_row_report")));
        }

        [Test]
        public void SimilarityReport_DifferentRowLengths_Throws()
        {
            string datasetPath = WriteDataset("different.txt", "1 0\n1 0 1\n");

            var exception = Assert.Throws<InvalidDataException>(() =>
                new DatasetChecker().DoSimilarityGraphicReport(datasetPath, Path.Combine(_workFolder, "different_report")));

            StringAssert.Contains("Data row 2 has 3 values", exception.Message);
        }

        #endregion

        #region 3.9: elapsed time and training logs

        [Test]
        public void FormatElapsedTime_MoreThanDay_HoursNotReset()
        {
            ClassicAssert.AreEqual("25:30:07", Logger.FormatElapsedTime(new TimeSpan(1, 1, 30, 7)));
            ClassicAssert.AreEqual("00:01:02", Logger.FormatElapsedTime(TimeSpan.FromSeconds(62)));
        }

        [Test]
        public void GetNewTrainingLogPath_ExistingLog_NotOverwritten()
        {
            DateTime time = new DateTime(2026, 12, 8, 10, 20, 30);

            string firstPath = Logger.GetNewTrainingLogPath(100, time);
            StringAssert.EndsWith("100_2026-12-08_10-20-30.txt", firstPath);

            Directory.CreateDirectory(Path.GetDirectoryName(firstPath)!);

            try
            {
                File.WriteAllText(firstPath, "first");

                string secondPath = Logger.GetNewTrainingLogPath(100, time);

                ClassicAssert.AreNotEqual(firstPath, secondPath);
                StringAssert.EndsWith("100_2026-12-08_10-20-30_2.txt", secondPath);
            }
            finally
            {
                File.Delete(firstPath);
            }
        }

        #endregion
    }
#pragma warning restore CS0618
}
