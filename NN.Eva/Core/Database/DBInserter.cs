using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using MySql.Data.MySqlClient;
using NN.Eva.Models;
using NN.Eva.Models.Database;
using NN.Eva.Services;
using NN.Eva.Services.Database;

namespace NN.Eva.Core.Database
{
    public class DBInserter
    {
        /// <summary>
        /// Database configuration
        /// </summary>
        public DatabaseConfig DatabaseConfiguration { get; set; }

        public DBInserter(DatabaseConfig databaseConfiguration)
        {
            DatabaseConfiguration = databaseConfiguration;
        }

        private const string ObsoleteRowByRowMessage = "Opens a connection for every row, without a transaction: a failure in the middle leaves a part of the network in the database, and every failed row writes its own error log. Use NeuralNetwork.SaveMemoryToDB: it saves the whole network in one transaction. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva";

        /// <summary>
        /// Maximum rows of one INSERT statement. A row of "weights" has 5 parameters,
        /// so a statement has at most 5000 parameters and stays far below max_allowed_packet (64 MB by default)
        /// </summary>
        internal const int RowsPerInsert = 1000;

        /// <summary>
        /// Saving the whole network (rows of "networks", "layers", "neurons" and "weights") through one connection
        /// in one transaction, by INSERT statements of up to RowsPerInsert rows.
        /// Before, every row was a separate INSERT with its own connection: 100 000 weights were 100 000 round trips,
        /// and a failure in the middle left a part of the network in the database
        /// </summary>
        /// <exception cref="MySqlException">The database is not available or an insert failed: nothing is saved
        /// (the transaction is rolled back when disposed)</exception>
        internal void InsertNetworkMemory(NetworkDBRecord network)
        {
            List<DBInsertBatch> batches = BuildInsertBatches(network, RowsPerInsert);

            using (MySqlConnection connection = DBSelector.OpenConnection(DatabaseConfiguration))
            using (MySqlTransaction transaction = connection.BeginTransaction())
            {
                foreach (DBInsertBatch batch in batches)
                {
                    using (var command = new MySqlCommand(batch.Query, connection, transaction))
                    {
                        for (int i = 0; i < batch.Values.Count; i++)
                        {
                            command.Parameters.AddWithValue(ParameterName(i), batch.Values[i]);
                        }

                        command.ExecuteNonQuery();
                    }
                }

                transaction.Commit();
            }
        }

        /// <summary>
        /// INSERT statements of the network: parents before children ("networks", "layers", "neurons", "weights"),
        /// so foreign keys are satisfied; every statement has up to rowsPerInsert rows.
        /// Values are passed as parameters and never become part of the SQL text
        /// </summary>
        internal static List<DBInsertBatch> BuildInsertBatches(NetworkDBRecord network, int rowsPerInsert)
        {
            if (rowsPerInsert <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(rowsPerInsert), rowsPerInsert, "A positive count of rows is expected.");
            }

            string userId = network.UserId.ToString();
            var batches = new List<DBInsertBatch>();

            // The columns follow the order of the tables (see DBSelector):
            AddInsertBatches(batches, "networks", rowsPerInsert, new[]
            {
                new object[] { network.Id.ToString(), userId, network.SavingDate, network.NetworkStructure, network.Iterations }
            });

            AddInsertBatches(batches, "layers", rowsPerInsert,
                network.Layers.Select((layer, number) => new object[] { layer.Id.ToString(), userId, network.Id.ToString(), number }));

            AddInsertBatches(batches, "neurons", rowsPerInsert,
                network.Layers.SelectMany(layer => layer.Neurons.Select((neuron, number) => new object[]
                {
                    neuron.Id.ToString(), userId, layer.Id.ToString(), number, neuron.OffsetValue, neuron.OffsetWeight
                })));

            AddInsertBatches(batches, "weights", rowsPerInsert,
                network.Layers.SelectMany(layer => layer.Neurons)
                              .SelectMany(neuron => neuron.Weights.Select((weight, number) => new object[]
                              {
                                  Guid.NewGuid().ToString(), userId, neuron.Id.ToString(), number, weight
                              })));

            return batches;
        }

        private static void AddInsertBatches(List<DBInsertBatch> batches, string tableName, int rowsPerInsert, IEnumerable<object[]> rows)
        {
            StringBuilder query = null;
            List<object> values = null;
            int rowsCount = 0;

            foreach (object[] row in rows)
            {
                if (query == null)
                {
                    // tableName is a constant of this class, never user input:
                    query = new StringBuilder("INSERT INTO ").Append(tableName).Append(" VALUES ");
                    values = new List<object>();
                }
                else
                {
                    query.Append(", ");
                }

                query.Append('(');

                for (int i = 0; i < row.Length; i++)
                {
                    if (i > 0)
                    {
                        query.Append(", ");
                    }

                    query.Append(ParameterName(values.Count));
                    values.Add(row[i]);
                }

                query.Append(')');
                rowsCount++;

                if (rowsCount == rowsPerInsert)
                {
                    batches.Add(new DBInsertBatch(tableName, query.ToString(), values, rowsCount));
                    query = null;
                    rowsCount = 0;
                }
            }

            if (query != null)
            {
                batches.Add(new DBInsertBatch(tableName, query.ToString(), values, rowsCount));
            }
        }

        private static string ParameterName(int index)
        {
            return "@p" + index.ToString(CultureInfo.InvariantCulture);
        }

        /// <summary>
        /// Date of the network's row: local time to the second (as before)
        /// </summary>
        internal static DateTime GetSavingDate()
        {
            DateTime now = DateTime.Now;
            return new DateTime(now.Year, now.Month, now.Day, now.Hour, now.Minute, now.Second);
        }

        /// <summary>
        /// Inserting networks data to table "networks"
        /// </summary>
        /// <param name="id"></param>
        /// <param name="userId"></param>
        /// <param name="iterations"></param>
        /// <param name="networkStructure"></param>
        [Obsolete(ObsoleteRowByRowMessage)]
        public void InsertNetwork(Guid id, Guid userId, int iterations, string networkStructure)
        {
            DateTime savingDate = GetSavingDate();

            // Values are passed as parameters and never become part of the SQL text.
            // The database is selected by the connection string.
            const string query = "INSERT INTO networks VALUES(@id, @userId, @savingDate, @networkStructure, @iterations)";

            InsertInTable(query, "networks",
                          new MySqlParameter("@id", id.ToString()),
                          new MySqlParameter("@userId", userId.ToString()),
                          new MySqlParameter("@savingDate", savingDate),
                          new MySqlParameter("@networkStructure", networkStructure),
                          new MySqlParameter("@iterations", iterations));
        }

        /// <summary>
        /// Inserting layers data to table "layers"
        /// </summary>
        /// <param name="id"></param>
        /// <param name="userId"></param>
        /// <param name="networkId"></param>
        /// <param name="number"></param>
        [Obsolete(ObsoleteRowByRowMessage)]
        public void InsertLayer(Guid id, Guid userId, Guid networkId, int number)
        {
            const string query = "INSERT INTO layers VALUES(@id, @userId, @networkId, @number)";

            InsertInTable(query, "layers",
                          new MySqlParameter("@id", id.ToString()),
                          new MySqlParameter("@userId", userId.ToString()),
                          new MySqlParameter("@networkId", networkId.ToString()),
                          new MySqlParameter("@number", number));
        }

        /// <summary>
        /// Inserting neurons data to table "neurons"
        /// </summary>
        /// <param name="id"></param>
        /// <param name="userId"></param>
        /// <param name="layerId"></param>
        /// <param name="number"></param>
        /// <param name="offsetValue"></param>
        /// <param name="offsetWeight"></param>
        [Obsolete(ObsoleteRowByRowMessage)]
        public void InsertNeuron(Guid id, Guid userId, Guid layerId, int number, double offsetValue, double offsetWeight)
        {
            const string query = "INSERT INTO neurons VALUES(@id, @userId, @layerId, @number, @offsetValue, @offsetWeight)";

            InsertInTable(query, "neurons",
                          new MySqlParameter("@id", id.ToString()),
                          new MySqlParameter("@userId", userId.ToString()),
                          new MySqlParameter("@layerId", layerId.ToString()),
                          new MySqlParameter("@number", number),
                          new MySqlParameter("@offsetValue", offsetValue),
                          new MySqlParameter("@offsetWeight", offsetWeight));
        }

        /// <summary>
        /// Inserting weights data to table "weights"
        /// </summary>
        /// <param name="neuronId"></param>
        /// <param name="userId"></param>
        /// <param name="number"></param>
        /// <param name="value"></param>
        [Obsolete(ObsoleteRowByRowMessage)]
        public void InsertWeight(Guid neuronId, Guid userId, int number, double value)
        {
            const string query = "INSERT INTO weights VALUES(@id, @userId, @neuronId, @number, @value)";

            InsertInTable(query, "weights",
                          new MySqlParameter("@id", Guid.NewGuid().ToString()),
                          new MySqlParameter("@userId", userId.ToString()),
                          new MySqlParameter("@neuronId", neuronId.ToString()),
                          new MySqlParameter("@number", number),
                          new MySqlParameter("@value", value));
        }

        /// <summary>
        /// Executing insert-query
        /// </summary>
        /// <param name="query">Parameterized query text</param>
        /// <param name="tableName"></param>
        /// <param name="parameters">Query parameters</param>
        private void InsertInTable(string query, string tableName, params MySqlParameter[] parameters)
        {
            // Connection to Database:
            MySqlConnection connection = null;

            try
            {
                connection = GetNewDBConnection();
            }
            catch (Exception ex)
            {
                Console.WriteLine("Error in connection to Database!");
                Logger.LogError(ErrorType.DBConnectionError, ex);
            }

            try
            {
                using (connection)
                {
                    connection.Open();
                    
                    using (var command = new MySqlCommand(query, connection))
                    {
                        command.Parameters.AddRange(parameters);
                        command.ExecuteNonQuery();
                    }

                    connection.Close();
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Insert-error in table \"{tableName}\"!");
                Logger.LogError(ErrorType.DBInsertError, $"Table '{tableName}'.\n" + ex);
            }
        }

        /// <summary>
        /// Getting new DB connect
        /// </summary>
        /// <returns></returns>
        private MySqlConnection GetNewDBConnection()
        {
            MySqlConnection connection = null;

            try
            {
                var dbConfigurator = new DatabaseConfigurator();

                connection = new MySqlConnection(dbConfigurator.ReturnDatabaseConnection(DatabaseConfiguration));
            }
            catch (Exception ex)
            {
                Console.WriteLine($"{DateTime.Now }\nException: {ex}");
                Logger.LogError(ErrorType.DBConnectionError, ex);
            }

            return connection;
        }
    }
}
