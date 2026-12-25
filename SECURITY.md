# Security

## Reporting a problem

Please do not open a public issue for it. Use **Report a vulnerability** on the
[Security page](https://github.com/okutue/lolusom/security) of this repository, which only the maintainers can see. Say
which version you use and how to see the problem, with made-up data.

Only the latest version gets fixes. lolusom is an alpha that is looked after in spare time, so there is no promise of how
fast.

## What lolusom does

- It only reads your sources. It writes the results you ask for, and temporary files.
- It sends nothing anywhere, except the requests to the sources that you name.
- Connection strings, headers, parameters, and the passwords and signatures in web addresses are left out of its messages,
  reports and `repr`. Text that a database or web server puts in its own error message is passed on.
- With `headers`, a web API may not lead to another server. No address may lead from `https://` to `http://`.
- Data from a source is escaped in the HTML report.

## What to look after yourself

- **Queries and locations are run as given.** Do not make them from text of people you do not trust: a query can do whatever
  its database user may, and a location can be any file or address that this computer can reach. Use a database user that can
  only read. A Delta table can name Parquet files outside its own folder, and these are read too.
- **Results hold real values** from your data: reports, CSV files, saved profiles, and error messages too. Share them by the same rules.
  In a CSV file, a value that starts with `=` is one, and a spreadsheet program may run it as a formula.
- **Masked data is not anonymous**, and whoever has the key of `mask` can turn it back. See
  [what mask does not hide](docs/usage.md#what-mask-does-not-hide).
- **Temporary files are not encrypted.** They are in the usual folder for these, and are deleted at the end. If the program is
  killed, copies of CSV files from cloud storage can stay behind.
- **A very large or damaged file** from someone else can use much memory and time. Set limits around the program if you read files
  of people you do not trust.
