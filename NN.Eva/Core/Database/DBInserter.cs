using System;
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

        /// <summary>
        /// Inserting networks data to table "networks"
        /// </summary>
        /// <param name="id"></param>
        /// <param name="userId"></param>
        /// <param name="iterations"></param>
        /// <param name="networkStructure"></param>
        public void InsertNetwork(Guid id, Guid userId, int iterations, string networkStructure)
        {
            DateTime now = DateTime.Now;
            DateTime savingDate = new DateTime(now.Year, now.Month, now.Day, now.Hour, now.Minute, now.Second);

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
