using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using NN.Eva.Core;
using NN.Eva.Core.Database;
using NN.Eva.Models;
using NN.Eva.Services;
using NN.Eva.Services.WeightsGenerator;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Saving a network to the database (8.3): the rows of the whole network are inserted by multi-row INSERT statements
    /// in one transaction. The statements are checked without a database server
    /// </summary>
    public class UnitTestDatabase
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 5, NeuronsByLayers = new[] { 7, 3, 2 } };

        private static readonly Guid UserId = Guid.NewGuid();

        private string _folder;

        [SetUp]
        public void Setup()
        {
            _folder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "DatabaseTest");

            if (Directory.Exists(_folder))
            {
                Directory.Delete(_folder, true);
            }

            Directory.CreateDirectory(_folder);
        }

        private NeuralNetwork CreateNetwork(NetworkStructure structure)
        {
            string path = Path.Combine(_folder, "memory.txt");
            new Generator().GenerateMemory(structure.InputVectorLength, structure.NeuronsByLayers, path);

            return new NeuralNetwork(FileManager.ReadMemoryFile(path), structure);
        }

        private static int WeightsCount(NetworkStructure structure)
        {
            int count = 0;

            for (int i = 0; i < structure.NeuronsByLayers.Length; i++)
            {
                count += structure.NeuronsByLayers[i] * (i == 0 ? structure.InputVectorLength : structure.NeuronsByLayers[i - 1]);
            }

            return count;
        }

        /// <summary>
        /// Rows of the table in the order of the statements: the values of every row
        /// </summary>
        private static List<object[]> GetRows(List<DBInsertBatch> batches, string tableName, int columnsCount)
        {
            return batches.Where(batch => batch.TableName == tableName)
                          .SelectMany(batch => Enumerable.Range(0, batch.RowsCount)
                                                         .Select(row => batch.Values.Skip(row * columnsCount).Take(columnsCount).ToArray()))
                          .ToList();
        }

        [Test]
        public void BuildInsertBatches_ParentsFirst_InBatchesOfRows()
        {
            NetworkDBRecord record = CreateNetwork(Structure).ToDBRecord(42, "5 7 3 2", UserId);

            List<DBInsertBatch> batches = DBInserter.BuildInsertBatches(record, 10);

            // 1 network, 3 layers, 12 neurons, 62 weights; before, every row was a query with its own connection (78 queries):
            CollectionAssert.AreEqual(new[] { "networks", "layers", "neurons", "neurons" }.Concat(Enumerable.Repeat("weights", 7)),
                                      batches.Select(batch => batch.TableName));
            CollectionAssert.AreEqual(new[] { 1, 3, 10, 2, 10, 10, 10, 10, 10, 10, 2 }, batches.Select(batch => batch.RowsCount));
            ClassicAssert.AreEqual(WeightsCount(Structure), batches.Where(batch => batch.TableName == "weights").Sum(batch => batch.RowsCount));
        }

        [Test]
        public void BuildInsertBatches_QueryHasParameterOfEveryValue()
        {
            NetworkDBRecord record = CreateNetwork(Structure).ToDBRecord(42, "5 7 3 2", UserId);

            List<DBInsertBatch> batches = DBInserter.BuildInsertBatches(record, 2);

            // The columns are named (before, "INSERT INTO layers VALUES(...)" depended on the order of the table's columns):
            ClassicAssert.AreEqual("INSERT INTO `layers` (`id`, `userId`, `networkId`, `number`) VALUES (@p0, @p1, @p2, @p3), (@p4, @p5, @p6, @p7)", batches[1].Query);
            ClassicAssert.AreEqual("INSERT INTO `layers` (`id`, `userId`, `networkId`, `number`) VALUES (@p0, @p1, @p2, @p3)", batches[2].Query);

            foreach (DBInsertBatch batch in batches)
            {
                // Values never become part of the SQL text:
                StringAssert.DoesNotContain(UserId.ToString(), batch.Query);

                int columnsCount = batch.Values.Count / batch.RowsCount;
                ClassicAssert.AreEqual(batch.RowsCount * columnsCount, batch.Values.Count);

                for (int i = 0; i < batch.Values.Count; i++)
                {
                    StringAssert.Contains("@p" + i + (i % columnsCount == columnsCount - 1 ? ")" : ","), batch.Query);
                }

                StringAssert.DoesNotContain("@p" + batch.Values.Count, batch.Query);
            }
        }

        [Test]
        public void BuildInsertBatches_RowsReproduceTheNetwork()
        {
            NeuralNetwork network = CreateNetwork(Structure);
            NetworkDBRecord record = network.ToDBRecord(42, "5 7 3 2", UserId);

            List<DBInsertBatch> batches = DBInserter.BuildInsertBatches(record, 4);

            // Columns: networks (id, userId, savingDate, networkStructure, iterations):
            object[] networkRow = GetRows(batches, "networks", 5).Single();
            ClassicAssert.AreEqual(network.Id.ToString(), networkRow[0]);
            ClassicAssert.AreEqual(UserId.ToString(), networkRow[1]);
            ClassicAssert.AreEqual("5 7 3 2", networkRow[3]);
            ClassicAssert.AreEqual(42, networkRow[4]);

            // layers (id, userId, networkId, number):
            List<object[]> layerRows = GetRows(batches, "layers", 4);
            CollectionAssert.AreEqual(record.Layers.Select(layer => layer.Id.ToString()), layerRows.Select(row => row[0]));
            CollectionAssert.AreEqual(new[] { 0, 1, 2 }, layerRows.Select(row => row[3]));
            ClassicAssert.IsTrue(layerRows.All(row => (string)row[2] == network.Id.ToString()));

            // neurons (id, userId, layerId, number, offsetValue, offsetWeight) and weights (id, userId, neuronId, number, value):
            List<object[]> neuronRows = GetRows(batches, "neurons", 6);
            List<object[]> weightRows = GetRows(batches, "weights", 5);
            ClassicAssert.AreEqual(Structure.NeuronsByLayers.Sum(), neuronRows.Count);

            var neuronsById = neuronRows.ToDictionary(row => (string)row[0]);

            for (int i = 0; i < record.Layers.Count; i++)
            {
                for (int k = 0; k < record.Layers[i].Neurons.Count; k++)
                {
                    NeuronDBRecord neuron = record.Layers[i].Neurons[k];
                    object[] neuronRow = neuronsById[neuron.Id.ToString()];

                    ClassicAssert.AreEqual(record.Layers[i].Id.ToString(), neuronRow[2]);
                    ClassicAssert.AreEqual(k, neuronRow[3]);
                    ClassicAssert.AreEqual(1.0, neuronRow[4]);
                    ClassicAssert.AreEqual(neuron.OffsetWeight, neuronRow[5]);

                    // The weights of the neuron, ordered by number, are the weights of the network:
                    double[] weights = weightRows.Where(row => (string)row[2] == neuron.Id.ToString())
                                                 .OrderBy(row => (int)row[3])
                                                 .Select(row => (double)row[4])
                                                 .ToArray();

                    CollectionAssert.AreEqual(neuron.Weights, weights);
                }
            }

            ClassicAssert.AreEqual(weightRows.Count, weightRows.Select(row => row[0]).Distinct().Count(), "Every weight row has its own id");
        }

        [Test]
        public void BuildInsertBatches_LargeNetwork_FewStatements()
        {
            // 100 000 weights: before, 100 000+ queries, each with its own connection
            var structure = new NetworkStructure { InputVectorLength = 100, NeuronsByLayers = new[] { 1000 } };
            NetworkDBRecord record = CreateNetwork(structure).ToDBRecord(1, "100 1000", UserId);

            List<DBInsertBatch> batches = DBInserter.BuildInsertBatches(record, DBInserter.RowsPerInsert);

            ClassicAssert.AreEqual(1 + 1 + 1 + 100, batches.Count);
            ClassicAssert.LessOrEqual(batches.Max(batch => batch.Values.Count), 6 * DBInserter.RowsPerInsert);
        }

        [Test]
        public void ToDBRecord_SavingDateUtcToSecond()
        {
            DateTime before = DateTime.UtcNow.AddSeconds(-1);
            NetworkDBRecord record = CreateNetwork(Structure).ToDBRecord(1, "", UserId);

            // Before, the local time of the saving machine:
            ClassicAssert.AreEqual(DateTimeKind.Utc, record.SavingDate.Kind);
            ClassicAssert.AreEqual(0, record.SavingDate.Millisecond);
            Assert.That(record.SavingDate, Is.InRange(before, DateTime.UtcNow));
        }

        [Test]
        public void Queries_NameTheirColumns()
        {
            // Before, "SELECT *" was read by column positions:
            ClassicAssert.AreEqual("SELECT `id` FROM `layers` WHERE `networkId` = @id ORDER BY `number`", DBSelector.LayersByNetworkQuery);
            ClassicAssert.AreEqual("SELECT `id`, `offsetValue`, `offsetWeight` FROM `neurons` WHERE `layerId` = @id ORDER BY `number`", DBSelector.NeuronsByLayerQuery);
            ClassicAssert.AreEqual("SELECT `value` FROM `weights` WHERE `neuronId` = @id ORDER BY `number`", DBSelector.WeightsByNeuronQuery);
            ClassicAssert.AreEqual("DELETE FROM `weights` WHERE `neuronId` = @id", DBSchema.DeleteQuery(DBSchema.Weights, DBSchema.NeuronIdColumn));
        }

        /// <summary>
        /// Columns of every table of docs/database/schema.sql
        /// </summary>
        private static Dictionary<string, List<string>> ReadSchemaSql()
        {
            string folder = TestContext.CurrentContext.TestDirectory;

            while (!File.Exists(Path.Combine(folder, "docs", "database", "schema.sql")))
            {
                folder = Path.GetDirectoryName(folder);
                ClassicAssert.IsNotNull(folder, "docs/database/schema.sql is not found");
            }

            var tables = new Dictionary<string, List<string>>();
            List<string> columns = null;

            foreach (string rawLine in File.ReadAllLines(Path.Combine(folder, "docs", "database", "schema.sql")))
            {
                string line = rawLine.Trim();

                if (line.StartsWith("CREATE TABLE", StringComparison.Ordinal))
                {
                    columns = new List<string>();
                    tables.Add(line.Split('`')[1], columns);
                }
                else if (columns != null && line.StartsWith("`", StringComparison.Ordinal))
                {
                    columns.Add(line.Split('`')[1]);
                }
                else if (line.StartsWith(")", StringComparison.Ordinal))
                {
                    columns = null;
                }
            }

            return tables;
        }

        [Test]
        public void DBSchema_MatchesSchemaSql()
        {
            Dictionary<string, List<string>> schemaSql = ReadSchemaSql();

            CollectionAssert.AreEquivalent(schemaSql.Keys, DBSchema.Tables.Select(table => table.Name));

            foreach (DBTable table in DBSchema.Tables)
            {
                // The library writes every column of the schema; a column of a query that is not in the schema fails here:
                CollectionAssert.AreEqual(schemaSql[table.Name], table.Columns, table.Name);
            }
        }

        [Test]
        public void OpenConnection_NoConfiguration_ArgumentNull()
        {
            // Before, a failed creation of the connection returned null, and NullReferenceException followed:
            Assert.Throws<ArgumentNullException>(() => DBSchema.OpenConnection(null));
        }

        [Test]
        public void BackupMemory_LocalAndWithUserId()
        {
            string memoryFolder = Path.Combine(_folder, "Users", UserId.ToString(), "Memory");
            var service = new ServiceEvaNN();
            ClassicAssert.IsTrue(service.CreateNetwork(memoryFolder, Structure));

            // A local backup without the database:
            ClassicAssert.IsTrue(service.BackupMemory(memoryFolder));
            ClassicAssert.AreEqual(1, Directory.GetDirectories(Path.Combine(memoryFolder, ".memory_backups")).Length);

            // The user id is passed explicitly, so the database configuration is required:
            Assert.Throws<ArgumentNullException>(() => service.BackupMemory(memoryFolder, null, UserId));

#pragma warning disable CS0618 // the overload that parses the user id from the folder
            ClassicAssert.IsTrue(service.BackupMemory(memoryFolder, null));
#pragma warning restore CS0618
        }

        [Test]
        public void BuildInsertBatches_WrongRowsPerInsert_Throws()
        {
            NetworkDBRecord record = CreateNetwork(Structure).ToDBRecord(1, "", UserId);

            Assert.Throws<ArgumentOutOfRangeException>(() => DBInserter.BuildInsertBatches(record, 0));
        }
    }
}
