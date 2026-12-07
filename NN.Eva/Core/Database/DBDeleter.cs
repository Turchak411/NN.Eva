using System;
using System.Collections.Generic;
using MySql.Data.MySqlClient;
using NN.Eva.Models;
using NN.Eva.Services;
using NN.Eva.Models.Database;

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

        /// <summary>
        /// Deleting the whole network (weights, neurons, layers and the network row) in one transaction.
        /// Layers and neurons are found in the database, so in-memory ids of the current network objects are not needed.
        /// </summary>
        /// <param name="networkId">Id of the network in table "networks"</param>
        /// <remarks>On error the transaction is rolled back when disposed and the exception is rethrown.</remarks>
        public void DeleteNetwork(Guid networkId)
        {
            using (MySqlConnection connection = DBSelector.OpenConnection(DatabaseConfiguration))
            using (MySqlTransaction transaction = connection.BeginTransaction())
            {
                List<Guid> layerIds = DBSelector.SelectIDs(connection, transaction, DBSelector.LayersByNetworkQuery, networkId);

                foreach (Guid layerId in layerIds)
                {
                    List<Guid> neuronIds = DBSelector.SelectIDs(connection, transaction, DBSelector.NeuronsByLayerQuery, layerId);

                    foreach (Guid neuronId in neuronIds)
                    {
                        Delete(connection, transaction, "weights", "neuronId", neuronId);
                    }

                    Delete(connection, transaction, "neurons", "layerId", layerId);
                }

                Delete(connection, transaction, "layers", "networkId", networkId);
                Delete(connection, transaction, "networks", "id", networkId);

                transaction.Commit();
            }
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
                using (MySqlConnection connection = DBSelector.OpenConnection(DatabaseConfiguration))
                {
                    Delete(connection, null, tableName, rowIdName, id);
                }
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.DBDeleteError, "Delete-error in table \"" + tableName + "\"!\nID: " + id + "\n" + ex);
                throw;
            }
        }

        private static void Delete(MySqlConnection connection, MySqlTransaction transaction, string tableName, string rowIdName, Guid id)
        {
            // tableName and rowIdName are constants from this class, never user input;
            // the id value is passed as a parameter:
            string query = "DELETE FROM `" + tableName + "` WHERE `" + rowIdName + "` = @id";

            using (var command = new MySqlCommand(query, connection, transaction))
            {
                command.Parameters.AddWithValue("@id", id.ToString());
                command.ExecuteNonQuery();
            }
        }
    }
}
