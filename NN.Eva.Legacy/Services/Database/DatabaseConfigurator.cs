using MySql.Data.MySqlClient;
using NN.Eva.Models.Database;

namespace NN.Eva.Services.Database
{
    public class DatabaseConfigurator
    {
        public string ReturnDatabaseConnection(DatabaseConfig config)
        {
            // The builder escapes values, so ';', '=' or quotes in a password
            // cannot break the connection string or inject extra options:
            var builder = new MySqlConnectionStringBuilder
            {
                Server = config.Server ?? string.Empty,
                Database = config.Database ?? string.Empty,
                UserID = config.UID ?? string.Empty,
                Password = config.Password ?? string.Empty,
                // Every query is a single statement, so multi-statement batches
                // are disabled as a second line of defence against SQL injection:
                AllowBatch = false
            };

            return builder.ConnectionString;
        }
    }
}
