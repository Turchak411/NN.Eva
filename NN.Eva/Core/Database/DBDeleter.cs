using System;
using MySql.Data.MySqlClient;
using NN.Eva.Models;
using NN.Eva.Services;
using NN.Eva.Models.Database;
using NN.Eva.Services.Database;

namespace NN.Eva.Core.Database
{
    public class DBDeleter
    {
        /// <summary>
        /// Database configuarion
        /// </summary>
        public DatabaseConfig DatabaseConfiguration { get; set; }

        public DBDeleter(DatabaseConfig databaseConfiguration)
        {
            DatabaseConfiguration = databaseConfiguration;
        }

        public void DeleteFromTableNetworks(Guid id)
        {
            DeleteFromTable(id, "networks", "id");
        }

        public void DeleteFromTableLayers(Guid networkId)
        {
            DeleteFromTable(networkId, "layers", "networkId");
        }

        public void DeleteFromTableNeurons(Guid layerId)
        {
            DeleteFromTable(layerId, "neurons", "layerId");
        }

        public void DeleteFromTableWeights(Guid neuronId)
        {
            DeleteFromTable(neuronId, "weights", "neuronId");
        }

        private void DeleteFromTable(Guid id, string tableName, string rowIdName)
        {
            try
            {
                // tableName and rowIdName are constants from this class, never user input;
                // the id value is passed as a parameter:
                string query = "DELETE FROM `" + tableName + "` WHERE `" + rowIdName + "` = @id";

                MySqlConnection connection = GetNewDBConnection();

                var command = new MySqlCommand(query, connection);
                command.Parameters.AddWithValue("@id", id.ToString());
                command.ExecuteNonQuery();
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.DBDeleteError, "Delete-error in table \"" + tableName + "\"!\nID: " + id + "\n" + ex);
            }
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
                Console.WriteLine($"{DateTime.Now }\nException: {ex}");
                Logger.LogError(ErrorType.DBConnectionError, ex);
            }

            return connection;
        }
    }
}
