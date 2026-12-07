using System;
using System.Collections.Generic;
using MySql.Data.MySqlClient;
using NN.Eva.Models;
using NN.Eva.Models.Database;
using NN.Eva.Services;
using NN.Eva.Services.Database;

namespace NN.Eva.Core.Database
{
    public class DBSelector
    {
        /// <summary>
        /// Database configuarion
        /// </summary>
        public DatabaseConfig DatabaseConfiguration { get; set; }

        public DBSelector(DatabaseConfig databaseConfiguration)
        {
            DatabaseConfiguration = databaseConfiguration;
        }

        public List<Guid> GetLayerIDList(Guid networkID)
        {
            const string query = "SELECT * FROM layers WHERE networkId = @id ORDER BY number";

            MySqlConnection connection = GetNewDBConnection();

            List<Guid> guidList = new List<Guid>();

            using (connection)
            {
                connection.Open();

                var command = new MySqlCommand(query, connection);
                command.Parameters.AddWithValue("@id", networkID.ToString());

                using (MySqlDataReader reader = command.ExecuteReader())
                {
                    while (reader.Read())
                    {
                        Guid guid = Guid.Parse(reader[0].ToString());

                        guidList.Add(guid);
                    }
                }

                connection.Close();
            }

            return guidList;
        }

        public List<Guid> GetNeuronsIDList(Guid layerID)
        {
            const string query = "SELECT * FROM neurons WHERE networkId = @id ORDER BY numberInLayer";

            MySqlConnection connection = GetNewDBConnection();

            List<Guid> guidList = new List<Guid>();

            using (connection)
            {
                connection.Open();

                var command = new MySqlCommand(query, connection);
                command.Parameters.AddWithValue("@id", layerID.ToString());

                using (MySqlDataReader reader = command.ExecuteReader())
                {
                    while (reader.Read())
                    {
                        Guid guid = Guid.Parse(reader[0].ToString());

                        guidList.Add(guid);
                    }
                }

                connection.Close();
            }

            return guidList;
        }

        public List<double> GetWeightsList(Guid neuronID)
        {
            const string query = "SELECT * FROM neurons WHERE networkId = @id ORDER BY numberInNeuron";

            MySqlConnection connection = GetNewDBConnection();

            List<double> weightList = new List<double>();

            using (connection)
            {
                connection.Open();

                var command = new MySqlCommand(query, connection);
                command.Parameters.AddWithValue("@id", neuronID.ToString());

                using (MySqlDataReader reader = command.ExecuteReader())
                {
                    while (reader.Read())
                    {
                        double weight = double.Parse(reader[0].ToString());

                        weightList.Add(weight);
                    }
                }

                connection.Close();
            }

            return weightList;
        }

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
                Console.WriteLine($"{DateTime.Now}\nException: {ex}");
                Logger.LogError(ErrorType.DBConnectionError, ex);
            }

            return connection;
        }
    }
}
